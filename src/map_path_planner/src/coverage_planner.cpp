#include <ros/ros.h>
#include <ros/package.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <deque>
#include <string>
#include <cmath>
#include <algorithm>
#include <set>

// 配置参数
const int INFLATION = 6;
const double RESOLUTION = 0.05;

// ====================== 工具函数 ======================

// 获取最大连通分量
cv::Mat getLargestComponent(const cv::Mat& binary)
{
    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8);
    if(n <= 1) return cv::Mat::zeros(binary.size(), CV_8UC1);

    int max_idx = 1, max_area = 0;
    for(int i = 1; i < n; i++)
    {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if(area > max_area) { max_area = area; max_idx = i; }
    }

    cv::Mat result;
    cv::compare(labels, max_idx, result, cv::CMP_EQ);
    result.convertTo(result, CV_8UC1);
    ROS_INFO("Largest component: %d cells", max_area);
    return result;
}

// BFS在safe_mask中找路径
std::vector<cv::Point> bfsPath(const cv::Mat& mask, cv::Point from, cv::Point to)
{
    if(from == to) return {};
    int h = mask.rows, w = mask.cols;
    std::vector<std::vector<bool>> visited(h, std::vector<bool>(w, false));
    std::vector<std::vector<cv::Point>> parent(h, std::vector<cv::Point>(w, {-1,-1}));
    std::deque<cv::Point> q;
    q.push_back(from);
    visited[from.y][from.x] = true;
    std::vector<cv::Point> dirs = {{-1,0},{1,0},{0,-1},{0,1},{-1,-1},{-1,1},{1,-1},{1,1}};

    while(!q.empty())
    {
        cv::Point cur = q.front(); q.pop_front();
        if(cur == to) break;
        for(auto& d : dirs)
        {
            int nx = cur.x + d.x, ny = cur.y + d.y;
            if(nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
            if(!mask.at<uchar>(ny, nx) || visited[ny][nx]) continue;
            visited[ny][nx] = true;
            parent[ny][nx] = cur;
            q.push_back({nx, ny});
        }
    }

    if(!visited[to.y][to.x]) return {};
    std::vector<cv::Point> path;
    for(cv::Point p = to; !(p == from); p = parent[p.y][p.x])
        path.push_back(p);
    std::reverse(path.begin(), path.end());
    return path;
}

// 在safe_mask内画线(逐像素检查可行 + Bresenham)
bool isLineSafe(const cv::Mat& mask, cv::Point a, cv::Point b)
{
    int x1 = a.x, y1 = a.y, x2 = b.x, y2 = b.y;
    int dx = abs(x2 - x1), dy = -abs(y2 - y1);
    int sx = (x1 < x2) ? 1 : -1, sy = (y1 < y2) ? 1 : -1;
    int err = dx + dy, cx = x1, cy = y1;

    while(!(cx == x2 && cy == y2))
    {
        if(!mask.at<uchar>(cy, cx)) return false;
        int e2 = 2 * err;
        if(e2 >= dy) { err += dy; cx += sx; }
        if(e2 <= dx) { err += dx; cy += sy; }
    }
    return mask.at<uchar>(y2, x2) != 0;
}

// =============== 弓子型覆盖路径 (参考full_cover_planner: 轮廓线扫描) ===============
std::vector<cv::Point> planBoustrophedon(const cv::Mat& safe_mask)
{
    int h = safe_mask.rows, w = safe_mask.cols;
    std::vector<cv::Point> path;

    // 1. 提取安全区域的外轮廓
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(safe_mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if(contours.empty()) return path;

    // 2. 找到主轮廓(面积最大)并PCA求主方向
    int main_idx = 0;
    double max_area = 0;
    for(size_t i = 0; i < contours.size(); i++) {
        double a = cv::contourArea(contours[i]);
        if(fabs(a) > max_area) { max_area = fabs(a); main_idx = i; }
    }

    cv::Mat contour_pts(contours[main_idx].size(), 2, CV_64F);
    for(size_t i = 0; i < contours[main_idx].size(); i++) {
        contour_pts.at<double>(i,0) = contours[main_idx][i].x;
        contour_pts.at<double>(i,1) = contours[main_idx][i].y;
    }
    cv::PCA pca(contour_pts, cv::Mat(), cv::PCA::DATA_AS_ROW);
    double vx = pca.eigenvectors.at<double>(0,0);
    double vy = pca.eigenvectors.at<double>(0,1);
    double len = sqrt(vx*vx + vy*vy);
    vx /= len; vy /= len;
    double theta = atan2(vy, vx);
    ROS_INFO("Boustrophedon PCA angle: %.1f deg", theta * 180.0 / CV_PI);

    // 3. 收集安全像素并投影
    std::vector<cv::Point> pts;
    for(int y = 0; y < h; y++)
        for(int x = 0; x < w; x++)
            if(safe_mask.at<uchar>(y, x))
                pts.push_back({x, y});
    if(pts.empty()) return path;

    std::vector<double> pp(pts.size()), pq(pts.size());
    double q_min = 1e18, q_max = -1e18;
    for(size_t i = 0; i < pts.size(); i++) {
        pp[i] = pts[i].x * vx + pts[i].y * vy;
        pq[i] = -pts[i].x * vy + pts[i].y * vx;
        if(pq[i] < q_min) q_min = pq[i];
        if(pq[i] > q_max) q_max = pq[i];
    }

    // 4. 按垂直投影q分带(带宽=INFLATION), 带内连续扫描主方向
    int b_start = (int)floor(q_min / INFLATION);
    int b_end   = (int)floor(q_max / INFLATION);

    auto addPt = [&](cv::Point p) {
        if(path.empty() || path.back() != p) path.push_back(p);
    };

    for(int b = b_start; b <= b_end; b++)
    {
        double q_center = (b + 0.5) * INFLATION;
        double q_low = q_center - 0.5, q_high = q_center + 0.5;

        std::vector<std::pair<double,int>> band_pts;
        for(size_t i = 0; i < pts.size(); i++)
            if(pq[i] >= q_low && pq[i] < q_high)
                band_pts.push_back({pp[i], (int)i});
        if(band_pts.empty()) continue;
        std::sort(band_pts.begin(), band_pts.end());

        // 沿主方向找连续安全段
        std::vector<std::pair<int,int>> segs;
        segs.push_back({0, 0});
        for(size_t i = 1; i < band_pts.size(); i++)
        {
            if(fabs(band_pts[i].first - band_pts[i-1].first) > INFLATION * 0.8)
                segs.push_back({(int)i, (int)i});
            else
                segs.back().second = i;
        }

        // 蛇形访问各段
        if(b % 2 == 0)
        {
            for(size_t s = 0; s < segs.size(); s++)
            {
                for(int i = segs[s].first; i <= segs[s].second; i++)
                    addPt(pts[band_pts[i].second]);
                if(s + 1 < segs.size())
                {
                    auto conn = bfsPath(safe_mask,
                        pts[band_pts[segs[s].second].second],
                        pts[band_pts[segs[s+1].first].second]);
                    for(auto& p : conn) addPt(p);
                }
            }
        }
        else
        {
            for(int s = (int)segs.size()-1; s >= 0; s--)
            {
                for(int i = segs[s].second; i >= segs[s].first; i--)
                    addPt(pts[band_pts[i].second]);
                if(s > 0)
                {
                    auto conn = bfsPath(safe_mask,
                        pts[band_pts[segs[s].first].second],
                        pts[band_pts[segs[s-1].second].second]);
                    for(auto& p : conn) addPt(p);
                }
            }
        }

        // 带间过渡
        if(b < b_end)
        {
            cv::Point cur = path.back();
            double nc = (b + 1.5) * INFLATION;
            double nl = nc - 0.5, nh = nc + 0.5;
            int best_idx = -1; double best_d = 1e18;
            for(size_t i = 0; i < pts.size(); i++)
                if(pq[i] >= nl && pq[i] < nh)
                {
                    double d = (pts[i].x-cur.x)*(pts[i].x-cur.x)+(pts[i].y-cur.y)*(pts[i].y-cur.y);
                    if(d < best_d) { best_d = d; best_idx = (int)i; }
                }
            if(best_idx >= 0)
            {
                auto conn = bfsPath(safe_mask, cur, pts[best_idx]);
                for(auto& p : conn) addPt(p);
            }
        }
    }

    return path;
}

// =============== 回字形(螺旋)全覆盖路径 ===============
std::vector<cv::Point> planSpiral(const cv::Mat& safe_mask)
{
    int h = safe_mask.rows, w = safe_mask.cols;
    std::vector<cv::Point> path;

    // 1. 距离变换
    cv::Mat dist;
    cv::distanceTransform(safe_mask, dist, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    double max_d;
    cv::minMaxLoc(dist, nullptr, &max_d);
    ROS_INFO("Spiral max distance: %.1f cells", max_d);

    auto addPt = [&](cv::Point p) {
        if(path.empty() || path.back() != p) path.push_back(p);
    };
    int max_band = (int)(max_d / INFLATION);

    // 2. 从外到内逐带扫描, 每带取中线(1格宽), 间距6格
    for(int band = max_band; band >= 0; band--)
    {
        double d_center = (band + 0.5) * INFLATION;
        double d_low = d_center - 0.5, d_high = d_center + 0.5;

        // 提取该带像素
        cv::Mat band_mask, bl, bh;
        cv::compare(dist, d_low,  bl, cv::CMP_GE);
        cv::compare(dist, d_high, bh, cv::CMP_LT);
        cv::bitwise_and(bl, bh, band_mask);
        cv::bitwise_and(band_mask, safe_mask, band_mask);
        int n_cells = cv::countNonZero(band_mask);
        if(n_cells < INFLATION) continue;

        // 收集该带内所有点
        std::vector<cv::Point> band_pts;
        for(int y = 0; y < h; y++)
            for(int x = 0; x < w; x++)
                if(band_mask.at<uchar>(y, x))
                    band_pts.push_back({x, y});
        if(band_pts.empty()) continue;

        // 对该带PCA求主方向, 沿主方向蛇形扫描
        cv::Mat pts_mat(band_pts.size(), 2, CV_64F);
        for(size_t i = 0; i < band_pts.size(); i++) {
            pts_mat.at<double>(i,0) = band_pts[i].x;
            pts_mat.at<double>(i,1) = band_pts[i].y;
        }
        cv::PCA pca(pts_mat, cv::Mat(), cv::PCA::DATA_AS_ROW);
        double vx = pca.eigenvectors.at<double>(0,0);
        double vy = pca.eigenvectors.at<double>(0,1);
        double len = sqrt(vx*vx+vy*vy);
        vx /= len; vy /= len;

        // 投影到主方向p和垂直方向q
        std::vector<std::pair<double,size_t>> q_order(band_pts.size());
        for(size_t i = 0; i < band_pts.size(); i++) {
            double q = -band_pts[i].x*vy + band_pts[i].y*vx;
            q_order[i] = {q, i};
        }
        std::sort(q_order.begin(), q_order.end());

        // 按q分条(条宽=INFLATION), 条内按p排序蛇形扫描
        double q0 = q_order.front().first, q1 = q_order.back().first;
        int n_strips = std::max(1, (int)((q1 - q0) / INFLATION));
        double strip_w = (q1 - q0) / n_strips;

        for(int s = 0; s < n_strips; s++)
        {
            double sq_low = q0 + s * strip_w;
            double sq_high = q0 + (s + 1) * strip_w;

            // 该条内的点
            std::vector<std::pair<double,size_t>> strip_pts;
            for(size_t i = 0; i < band_pts.size(); i++) {
                double qv = -band_pts[i].x*vy + band_pts[i].y*vx;
                if(qv >= sq_low && qv < sq_high)
                    strip_pts.push_back({band_pts[i].x*vx + band_pts[i].y*vy, i});
            }
            if(strip_pts.size() < INFLATION) continue;
            std::sort(strip_pts.begin(), strip_pts.end());

            // 沿主方向找连续段
            std::vector<std::pair<int,int>> segs;
            segs.push_back({0,0});
            for(size_t i = 1; i < strip_pts.size(); i++) {
                if(fabs(strip_pts[i].first-strip_pts[i-1].first) > INFLATION*0.8)
                    segs.push_back({(int)i,(int)i});
                else
                    segs.back().second = i;
            }

            bool dir_even = ((band + s) % 2 == 0);
            if(dir_even)
            {
                for(size_t sg = 0; sg < segs.size(); sg++)
                {
                    for(int i = segs[sg].first; i <= segs[sg].second; i++)
                        addPt(band_pts[strip_pts[i].second]);
                    if(sg + 1 < segs.size())
                    {
                        auto conn = bfsPath(safe_mask,
                            band_pts[strip_pts[segs[sg].second].second],
                            band_pts[strip_pts[segs[sg+1].first].second]);
                        for(auto& p : conn) addPt(p);
                    }
                }
            }
            else
            {
                for(int sg = (int)segs.size()-1; sg >= 0; sg--)
                {
                    for(int i = segs[sg].second; i >= segs[sg].first; i--)
                        addPt(band_pts[strip_pts[i].second]);
                    if(sg > 0)
                    {
                        auto conn = bfsPath(safe_mask,
                            band_pts[strip_pts[segs[sg].first].second],
                            band_pts[strip_pts[segs[sg-1].second].second]);
                        for(auto& p : conn) addPt(p);
                    }
                }
            }
        }

        // 带间过渡
        if(band > 0 && !path.empty())
        {
            cv::Point cur = path.back();
            double nl = (band - 1) * INFLATION, nh = band * INFLATION;
            int best_idx = -1; double best_d = 1e18;
            for(int y = 0; y < h; y++)
                for(int x = 0; x < w; x++)
                {
                    float d = dist.at<float>(y, x);
                    if(d >= nl && d < nh && safe_mask.at<uchar>(y, x))
                    {
                        double dd = (x-cur.x)*(x-cur.x)+(y-cur.y)*(y-cur.y);
                        if(dd < best_d) { best_d = dd; best_idx = (int)(y*w+x); }
                    }
                }
            if(best_idx >= 0)
            {
                int by = best_idx / w, bx = best_idx % w;
                auto conn = bfsPath(safe_mask, cur, {bx, by});
                for(auto& p : conn) addPt(p);
            }
        }
    }

    return path;
}

// =============== 可视化 (map.png背景+蓝色路径线) ===============
void saveCoverageImage(const std::string& filename,
                       const cv::Mat& original_map,
                       const cv::Mat& safe_mask,
                       const std::vector<cv::Point>& path,
                       const std::string& label)
{
    cv::Mat show_img;
    cv::cvtColor(original_map, show_img, cv::COLOR_GRAY2BGR);

    // 画路径 (蓝色线条, 裁剪到安全区域)
    cv::Mat path_layer = cv::Mat::zeros(original_map.size(), CV_8UC3);
    for(size_t i = 1; i < path.size(); i++)
        cv::line(path_layer, path[i-1], path[i], cv::Scalar(255, 0, 0), 2);

    for(int y = 0; y < original_map.rows; y++)
        for(int x = 0; x < original_map.cols; x++)
            if(path_layer.at<cv::Vec3b>(y, x)[0] > 0 && safe_mask.at<uchar>(y, x))
                show_img.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 0, 0);

    // 起终点
    if(!path.empty())
    {
        cv::circle(show_img, path.front(), 5, cv::Scalar(0, 255, 0), -1);
        cv::circle(show_img, path.back(),  5, cv::Scalar(0, 0, 255), -1);
    }

    cv::putText(show_img, label, cv::Point(10, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
    char buf[64];
    snprintf(buf, sizeof(buf), "Waypoints: %zu", path.size());
    cv::putText(show_img, buf, cv::Point(10, 60),
                cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1);

    cv::imwrite(filename, show_img);
    ROS_INFO("Saved: %s (%zu waypoints)", filename.c_str(), path.size());
}

// =============== 坐标保存 ===============
void savePathTxt(const std::string& filename,
                 const std::vector<cv::Point>& path_pixel,
                 int map_h)
{
    FILE* fp = fopen(filename.c_str(), "w");
    if(!fp) { ROS_ERROR("Cannot write %s", filename.c_str()); return; }
    fprintf(fp, "# coverage_path (pixel_x, pixel_y, rviz_x, rviz_y)\n");
    fprintf(fp, "# resolution=%.3f, frame_id=map, inflation=%d\n", RESOLUTION, INFLATION);
    for(auto& pt : path_pixel)
    {
        double rx = pt.x * RESOLUTION;
        double ry = (map_h - 1 - pt.y) * RESOLUTION;
        fprintf(fp, "%d %d %.3f %.3f\n", pt.x, pt.y, rx, ry);
    }
    fclose(fp);
    ROS_INFO("Saved: %s (%zu points)", filename.c_str(), path_pixel.size());
}

// ====================== 主函数 ======================
int main(int argc, char** argv)
{
    ros::init(argc, argv, "coverage_planner");
    ros::NodeHandle nh;

    std::string map_path = ros::package::getPath("map_path_planner") + "/config/map.png";
    std::string out_dir   = ros::package::getPath("map_path_planner") + "/config/";

    // 加载原始地图
    ROS_INFO("Loading map: %s", map_path.c_str());
    cv::Mat map_img = cv::imread(map_path, cv::IMREAD_GRAYSCALE);
    if(map_img.empty()) { ROS_ERROR("Failed to load map!"); return -1; }
    ROS_INFO("Map size: %d x %d", map_img.cols, map_img.rows);

    // 自由空间 & 最大连通分量
    cv::Mat free_mask;
    cv::threshold(map_img, free_mask, 49, 255, cv::THRESH_BINARY);
    cv::Mat largest = getLargestComponent(free_mask);

    // 障碍物膨胀掩码 (安全距离6栅格)
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                        cv::Size(2*INFLATION+1, 2*INFLATION+1));
    cv::Mat dilated_obs;
    cv::threshold(map_img, dilated_obs, 49, 255, cv::THRESH_BINARY_INV);
    cv::dilate(dilated_obs, dilated_obs, kernel);

    // 安全区域 = 最大连通分量 - 膨胀障碍物(6栅格)
    cv::Mat safe_mask = largest.clone();
    safe_mask.setTo(0, dilated_obs);
    int safe_total = cv::countNonZero(safe_mask);
    ROS_INFO("Total safe cells: %d / %d free cells", safe_total, cv::countNonZero(free_mask));

    // === 弓子型: 覆盖全部安全区域 ===
    if(safe_total >= 100)
    {
        ROS_INFO("Planning boustrophedon on full safe area...");
        auto bous = planBoustrophedon(safe_mask);
        saveCoverageImage(out_dir + "coverage_boustrophedon.png", map_img, safe_mask,
                          bous, "Boustrophedon");
        savePathTxt(out_dir + "coverage_boustrophedon.txt", bous, map_img.rows);
    }

    // === 回字形: 覆盖全部安全区域 ===
    if(safe_total >= 100)
    {
        ROS_INFO("Planning spiral on full safe area...");
        auto spiral = planSpiral(safe_mask);
        saveCoverageImage(out_dir + "coverage_spiral.png", map_img, safe_mask,
                          spiral, "Spiral");
        savePathTxt(out_dir + "coverage_spiral.txt", spiral, map_img.rows);
    }

    ROS_INFO("=== Coverage planning done! ===");
    return 0;
}
