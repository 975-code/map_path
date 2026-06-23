#include <ros/ros.h>
#include <ros/package.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <deque>
#include <string>
#include <cmath>
#include <algorithm>
#include <set>
#include <cstdio>
#include <map>
#include <ctime>
#include <functional>

// 配置参数
const int INFLATION = 6;
const double RESOLUTION = 0.05;
const int MIN_COMPONENT_AREA = 50;
// BCD自动决定cell数量, 无需预设

// ====================== 工具函数 ======================

// BFS在mask中找路径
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
            // 对角移动必须检查两个中间角点, 防止切角穿越障碍
            if(d.x != 0 && d.y != 0) {
                if(!mask.at<uchar>(cur.y, nx) || !mask.at<uchar>(ny, cur.x)) continue;
            }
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

// =============== 路径线段安全性校验 ===============
// Bresenham直线逐像素检查是否全部在安全区域内
static bool isSegmentSafe(const cv::Mat& safe_mask, cv::Point a, cv::Point b)
{
    int x1 = a.x, y1 = a.y, x2 = b.x, y2 = b.y;
    int dx = abs(x2 - x1), dy = -abs(y2 - y1);
    int sx = (x1 < x2) ? 1 : -1, sy = (y1 < y2) ? 1 : -1;
    int err = dx + dy, cx = x1, cy = y1;
    while(!(cx == x2 && cy == y2))
    {
        if(!safe_mask.at<uchar>(cy, cx)) return false;
        int e2 = 2 * err;
        bool moved_x = false, moved_y = false;
        if(e2 >= dy) { err += dy; cx += sx; moved_x = true; }
        if(e2 <= dx) { err += dx; cy += sy; moved_y = true; }
        // 对角移动时检查两个中间角点
        if(moved_x && moved_y) {
            if(!safe_mask.at<uchar>(cy - sy, cx) || !safe_mask.at<uchar>(cy, cx - sx))
                return false;
        }
    }
    return safe_mask.at<uchar>(y2, x2) != 0;
}

// =============== 路径安全后处理 ===============
// 迭代检查所有相邻航点间的直线, 若穿越障碍则插入安全路径
// BFS优先, BFS失败时用中点插值法分割线段确保安全
static std::vector<cv::Point> ensureSafePath(const cv::Mat& safe_mask,
                                              std::vector<cv::Point> path)
{
    if(path.size() < 2) return path;

    int total_fixed = 0;

    // 外层迭代: BFS安全路径修复
    for(int iteration = 0; iteration < 5; iteration++)
    {
        std::vector<cv::Point> result;
        result.reserve(path.size());
        result.push_back(path[0]);

        int unsafe_count = 0;
        for(size_t i = 1; i < path.size(); i++)
        {
            if(isSegmentSafe(safe_mask, path[i-1], path[i]))
            {
                result.push_back(path[i]);
            }
            else
            {
                unsafe_count++;
                auto safe_conn = bfsPath(safe_mask, path[i-1], path[i]);
                if(!safe_conn.empty())
                {
                    result.insert(result.end(), safe_conn.begin(), safe_conn.end());
                }
                else
                {
                    // BFS失败, 暂时保留原样, 由后续中点插值处理
                    result.push_back(path[i]);
                }
            }
        }

        total_fixed += unsafe_count;
        if(unsafe_count == 0) break;
        path = std::move(result);
    }

    // 内层迭代: 中点插值处理残余不安全线段
    // 不断从中点分割直到所有线段都安全
    for(int split_pass = 0; split_pass < 15; split_pass++)
    {
        std::vector<cv::Point> result;
        result.reserve(path.size() * 2);
        result.push_back(path[0]);

        int splits = 0;
        for(size_t i = 1; i < path.size(); i++)
        {
            if(isSegmentSafe(safe_mask, path[i-1], path[i]))
            {
                result.push_back(path[i]);
            }
            else
            {
                splits++;
                cv::Point mid((path[i-1].x + path[i].x) / 2,
                              (path[i-1].y + path[i].y) / 2);

                // 中点本身就是安全点 → 直接分割
                if(safe_mask.at<uchar>(mid.y, mid.x))
                {
                    result.push_back(mid);
                }
                else
                {
                    // 在5x5邻域内找安全点
                    bool found = false;
                    for(int dy = -2; dy <= 2 && !found; dy++)
                        for(int dx = -2; dx <= 2 && !found; dx++)
                        {
                            int nx = mid.x + dx, ny = mid.y + dy;
                            if(nx >= 0 && ny >= 0 &&
                               nx < safe_mask.cols && ny < safe_mask.rows &&
                               safe_mask.at<uchar>(ny, nx))
                            {
                                result.push_back(cv::Point(nx, ny));
                                found = true;
                            }
                        }
                    if(!found) {
                        // 实在找不到安全点, 直接连
                        total_fixed++; // 计入但不分割
                    }
                }
                result.push_back(path[i]);
            }
        }

        if(splits == 0) break;
        // 去重: 移除连续重复的点
        std::vector<cv::Point> deduped;
        for(auto& p : result)
            if(deduped.empty() || deduped.back() != p)
                deduped.push_back(p);
        path = std::move(deduped);
    }

    if(total_fixed > 0)
        ROS_INFO("  Path safety fix: %d unsafe segments repaired, %zu waypoints",
                 total_fixed, path.size());
    return path;
}

// =============== 弓字型覆盖路径 ===============
std::vector<cv::Point> planBoustrophedon(const cv::Mat& safe_mask)
{
    int h = safe_mask.rows, w = safe_mask.cols;
    std::vector<cv::Point> path;

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(safe_mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if(contours.empty()) return path;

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
    ROS_INFO("  Boustrophedon PCA angle: %.1f deg", theta * 180.0 / CV_PI);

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

        std::vector<std::pair<int,int>> segs;
        segs.push_back({0, 0});
        for(size_t i = 1; i < band_pts.size(); i++)
        {
            if(fabs(band_pts[i].first - band_pts[i-1].first) > INFLATION * 0.8)
                segs.push_back({(int)i, (int)i});
            else
                segs.back().second = i;
        }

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

    return ensureSafePath(safe_mask, path);
}

// =============== 回字形(螺旋)全覆盖路径 ===============
std::vector<cv::Point> planSpiral(const cv::Mat& safe_mask)
{
    int h = safe_mask.rows, w = safe_mask.cols;
    std::vector<cv::Point> path;

    cv::Mat dist;
    cv::distanceTransform(safe_mask, dist, cv::DIST_L2, cv::DIST_MASK_PRECISE);
    double max_d;
    cv::minMaxLoc(dist, nullptr, &max_d);
    ROS_INFO("  Spiral max distance: %.1f cells", max_d);

    auto addPt = [&](cv::Point p) {
        if(path.empty() || path.back() != p) path.push_back(p);
    };
    int max_band = (int)(max_d / INFLATION);

    for(int band = max_band; band >= 0; band--)
    {
        double d_center = (band + 0.5) * INFLATION;
        double d_low = d_center - 0.5, d_high = d_center + 0.5;

        cv::Mat band_mask, bl, bh;
        cv::compare(dist, d_low,  bl, cv::CMP_GE);
        cv::compare(dist, d_high, bh, cv::CMP_LT);
        cv::bitwise_and(bl, bh, band_mask);
        cv::bitwise_and(band_mask, safe_mask, band_mask);
        int n_cells = cv::countNonZero(band_mask);
        if(n_cells < INFLATION) continue;

        std::vector<cv::Point> band_pts;
        for(int y = 0; y < h; y++)
            for(int x = 0; x < w; x++)
                if(band_mask.at<uchar>(y, x))
                    band_pts.push_back({x, y});
        if(band_pts.empty()) continue;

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

        std::vector<std::pair<double,size_t>> q_order(band_pts.size());
        for(size_t i = 0; i < band_pts.size(); i++) {
            double q = -band_pts[i].x*vy + band_pts[i].y*vx;
            q_order[i] = {q, i};
        }
        std::sort(q_order.begin(), q_order.end());

        double q0 = q_order.front().first, q1 = q_order.back().first;
        int n_strips = std::max(1, (int)((q1 - q0) / INFLATION));
        double strip_w = (q1 - q0) / n_strips;

        for(int s = 0; s < n_strips; s++)
        {
            double sq_low = q0 + s * strip_w;
            double sq_high = q0 + (s + 1) * strip_w;

            std::vector<std::pair<double,size_t>> strip_pts;
            for(size_t i = 0; i < band_pts.size(); i++) {
                double qv = -band_pts[i].x*vy + band_pts[i].y*vx;
                if(qv >= sq_low && qv < sq_high)
                    strip_pts.push_back({band_pts[i].x*vx + band_pts[i].y*vy, i});
            }
            if(strip_pts.size() < INFLATION) continue;
            std::sort(strip_pts.begin(), strip_pts.end());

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

    return ensureSafePath(safe_mask, path);
}

// =============== BCD区域分解 (距离变换 + 自适应分水岭) ===============
// 基于距离变换和局部极大值进行区域分解:
//   1. 计算mask到障碍物的距离变换
//   2. 在距离变换上使用多级阈值找局部极大值作为种子点
//   3. 用距离加权Voronoi将每个像素分配给最近的"中心"
//   4. 合并过小区域 (< 3% 总面积)
//   5. 区域边界位于"狭窄通道"(门/走廊)处, 形状规整自然
// 返回: vector<cv::Mat> — 每个区域的二值掩码
std::vector<cv::Mat> segmentByBCD(const cv::Mat& mask,
                                  double& out_vx, double& out_vy)
{
    int h = mask.rows, w = mask.cols;

    // 收集所有前景像素
    std::vector<cv::Point> all_pts;
    for(int y = 0; y < h; y++)
        for(int x = 0; x < w; x++)
            if(mask.at<uchar>(y, x))
                all_pts.push_back({x, y});
    int n_all = (int)all_pts.size();

    // PCA求主方向(用于编号排序)
    double cx = 0, cy = 0;
    for(auto& p : all_pts) { cx += p.x; cy += p.y; }
    cx /= n_all; cy /= n_all;
    double xx = 0, yy = 0, xy = 0;
    for(auto& p : all_pts) {
        double dx = p.x - cx, dy = p.y - cy;
        xx += dx * dx; yy += dy * dy; xy += dx * dy;
    }
    double theta = 0.5 * atan2(2 * xy, xx - yy);
    out_vx = cos(theta);
    out_vy = sin(theta);
    ROS_INFO("BCD segmentation PCA angle: %.1f deg", theta * 180.0 / CV_PI);

    // 1. 距离变换
    cv::Mat dist;
    cv::distanceTransform(mask, dist, cv::DIST_L2, cv::DIST_MASK_PRECISE);

    double max_dist;
    cv::minMaxLoc(dist, nullptr, &max_dist);
    ROS_INFO("  Max distance to obstacle: %.1f cells", max_dist);

    // 2. 自适应参数: 根据总面积决定种子数量和最小间距
    //    种子数量: 每2000像素约一个种子, 范围[3, 30]
    //    种子间距: 范围[20, 60], 面积越大间距越大
    int adaptive_max_seeds = std::max(3, std::min(30, n_all / 2000));
    int adaptive_min_dist  = std::max(20, std::min(60, (int)(sqrt(n_all) / 3)));
    ROS_INFO("  Adaptive: max_seeds=%d, min_seed_dist=%d, total_px=%d",
             adaptive_max_seeds, adaptive_min_dist, n_all);

    // 形态学膨胀找局部极大值
    cv::Mat dilated;
    cv::Mat morph_kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
    cv::dilate(dist, dilated, morph_kernel);

    std::vector<cv::Point> final_seeds;

    // 多级阈值递进: 从高到低逐步降低距离阈值, 直到找到足够种子
    double thresh_pcts[] = {0.30, 0.20, 0.10, 0.05};
    for (int ti = 0; ti < 4 && (int)final_seeds.size() < adaptive_max_seeds; ti++) {
        double dist_thresh = std::min(30.0, max_dist * thresh_pcts[ti]);

        std::vector<cv::Point> seeds;
        for(int y = 0; y < h; y++) {
            for(int x = 0; x < w; x++) {
                if(mask.at<uchar>(y, x) &&
                   std::abs(dist.at<float>(y, x) - dilated.at<float>(y, x)) < 0.01f &&
                   dist.at<float>(y, x) >= dist_thresh) {
                    seeds.push_back({x, y});
                }
            }
        }

        std::sort(seeds.begin(), seeds.end(), [&](const cv::Point& a, const cv::Point& b) {
            return dist.at<float>(a.y, a.x) > dist.at<float>(b.y, b.x);
        });

        final_seeds.clear();
        for(auto& s : seeds) {
            bool too_close = false;
            for(auto& fs : final_seeds) {
                double d = sqrt((s.x-fs.x)*(s.x-fs.x) + (s.y-fs.y)*(s.y-fs.y));
                if(d < adaptive_min_dist) { too_close = true; break; }
            }
            if(!too_close) {
                final_seeds.push_back(s);
                if((int)final_seeds.size() >= adaptive_max_seeds) break;
            }
        }
        ROS_INFO("  Threshold %.2f: raw=%zu, final=%zu",
                 thresh_pcts[ti], seeds.size(), final_seeds.size());
    }

    // 如果局部极大值法仍然得不到足够种子(如狭长走廊), 使用网格采样
    if((int)final_seeds.size() < 3) {
        ROS_WARN("  Local maxima insufficient (%zu), fallback to grid sampling", final_seeds.size());
        int grid_step = std::max(30, (int)(sqrt(n_all) / 4));
        std::vector<cv::Point> grid_seeds;

        for(int gy = grid_step/2; gy < h; gy += grid_step) {
            for(int gx = grid_step/2; gx < w; gx += grid_step) {
                if(!mask.at<uchar>(gy, gx)) continue;
                // 在grid_step窗口内找距离障碍物最远的点作为该格代表
                int best_bx = gx, best_by = gy;
                float best_d = -1;
                int half = grid_step / 2;
                for(int dy = -half; dy <= half; dy++) {
                    for(int dx = -half; dx <= half; dx++) {
                        int nx = gx + dx, ny = gy + dy;
                        if(nx >= 0 && ny >= 0 && nx < w && ny < h &&
                           mask.at<uchar>(ny, nx) &&
                           dist.at<float>(ny, nx) > best_d) {
                            best_d = dist.at<float>(ny, nx);
                            best_bx = nx; best_by = ny;
                        }
                    }
                }
                if(best_d >= 5.0)
                    grid_seeds.push_back({best_bx, best_by});
            }
        }

        std::sort(grid_seeds.begin(), grid_seeds.end(), [&](const cv::Point& a, const cv::Point& b) {
            return dist.at<float>(a.y, a.x) > dist.at<float>(b.y, b.x);
        });
        final_seeds.clear();
        int grid_min_dist = std::max(15, adaptive_min_dist * 2 / 3);
        for(auto& s : grid_seeds) {
            bool too_close = false;
            for(auto& fs : final_seeds) {
                double d = sqrt((s.x-fs.x)*(s.x-fs.x) + (s.y-fs.y)*(s.y-fs.y));
                if(d < grid_min_dist) { too_close = true; break; }
            }
            if(!too_close) {
                final_seeds.push_back(s);
                if((int)final_seeds.size() >= adaptive_max_seeds * 3 / 2) break;
            }
        }
    }

    int num_seeds = (int)final_seeds.size();
    ROS_INFO("  Final seeds: %d", num_seeds);

    if(num_seeds < 2) {
        ROS_WARN("  Too few seeds (%d), fallback to single region", num_seeds);
        std::vector<cv::Mat> fallback(1, mask.clone());
        return fallback;
    }

    // 3. 自适应权重: 种子越多/区域越密, 权重越大, 鼓励更紧凑的区域
    double weight_factor = std::max(0.5, std::min(2.0, n_all / 8000.0));
    double voronoi_weight = std::min(0.6, 0.25 + 0.25 * (num_seeds / (double)adaptive_max_seeds));
    voronoi_weight *= weight_factor;
    voronoi_weight = std::min(0.7, std::max(0.2, voronoi_weight));

    cv::Mat regions = cv::Mat::zeros(h, w, CV_32S);
    std::vector<int> region_sizes(num_seeds, 0);

    for(int y = 0; y < h; y++) {
        for(int x = 0; x < w; x++) {
            if(!mask.at<uchar>(y, x)) continue;
            float d_val = dist.at<float>(y, x);

            int best_seed = 0;
            double best_cost = 1e30;
            for(int s = 0; s < num_seeds; s++) {
                double dx = x - final_seeds[s].x;
                double dy = y - final_seeds[s].y;
                double dist_to_seed = sqrt(dx*dx + dy*dy);
                // 代价 = 到种子的距离 - 当前位置的距离值 * 权重
                // 权重越大, 区域越向开阔中心聚集
                double cost = dist_to_seed - d_val * voronoi_weight;
                if(cost < best_cost) {
                    best_cost = cost;
                    best_seed = s;
                }
            }
            regions.at<int>(y, x) = best_seed + 1;
            region_sizes[best_seed]++;
        }
    }

    // 打印区域大小
    for(int s = 0; s < num_seeds; s++) {
        ROS_INFO("  Region %d: seed=(%d,%d) dist=%.1f, %d pixels (%.1f%%)",
                 s+1, final_seeds[s].x, final_seeds[s].y,
                 dist.at<float>(final_seeds[s].y, final_seeds[s].x),
                 region_sizes[s], 100.0 * region_sizes[s] / n_all);
    }

    // 4. 合并过小区域 (< 8% 总面积) 到相邻区域
    //    使用并查集(Union-Find)避免合并链循环
    int merge_min_pixels = (int)(n_all * 0.08);

    // 统计每个区域的边界接触长度
    std::vector<std::map<int,int>> border_contacts(num_seeds);
    for(int y = 1; y < h-1; y++) {
        for(int x = 1; x < w-1; x++) {
            int lbl = regions.at<int>(y, x);
            if(lbl <= 0) continue;
            int s = lbl - 1;
            int nb[4] = {regions.at<int>(y-1, x), regions.at<int>(y+1, x),
                         regions.at<int>(y, x-1), regions.at<int>(y, x+1)};
            for(int ni = 0; ni < 4; ni++) {
                if(nb[ni] > 0 && nb[ni] != lbl)
                    border_contacts[s][nb[ni] - 1]++;
            }
        }
    }

    // 并查集初始化
    std::vector<int> uf_parent(num_seeds);
    for(int s = 0; s < num_seeds; s++) uf_parent[s] = s;

    std::function<int(int)> uf_find = [&](int x) -> int {
        if(uf_parent[x] != x) uf_parent[x] = uf_find(uf_parent[x]);
        return uf_parent[x];
    };
    auto uf_unite = [&](int a, int b) {
        int ra = uf_find(a), rb = uf_find(b);
        if(ra != rb) uf_parent[ra] = rb;
    };

    // 合并决策: 小区域→接触最多的邻居 (并查集天然避免循环)
    for(int s = 0; s < num_seeds; s++) {
        if(region_sizes[s] >= merge_min_pixels) continue;
        if(border_contacts[s].empty()) continue;

        int best_nb = -1, best_cnt = 0;
        for(auto& bc : border_contacts[s]) {
            if(bc.second > best_cnt) {
                best_cnt = bc.second;
                best_nb = bc.first;
            }
        }
        if(best_nb >= 0 && uf_find(s) != uf_find(best_nb)) {
            uf_unite(s, best_nb);
            ROS_INFO("  Merging region %d (%d px) into region %d (border=%d)",
                     s+1, region_sizes[s], best_nb+1, best_cnt);
        }
    }

    // 执行合并: 重新标记所有像素
    for(int y = 0; y < h; y++) {
        for(int x = 0; x < w; x++) {
            int lbl = regions.at<int>(y, x);
            if(lbl > 0)
                regions.at<int>(y, x) = uf_find(lbl - 1) + 1;
        }
    }

    // 重新统计区域大小
    std::vector<int> merged_sizes(num_seeds, 0);
    for(int y = 0; y < h; y++) {
        for(int x = 0; x < w; x++) {
            int lbl = regions.at<int>(y, x);
            if(lbl > 0) merged_sizes[lbl - 1]++;
        }
    }

    // 构建保留下来的种子列表 (每个set只保留根节点)
    std::vector<bool> is_root(num_seeds, false);
    for(int s = 0; s < num_seeds; s++)
        if(uf_find(s) == s && merged_sizes[s] > 0)
            is_root[s] = true;

    std::vector<cv::Point> kept_seeds;
    std::vector<int> old_to_new(num_seeds, -1);
    for(int s = 0; s < num_seeds; s++) {
        if(is_root[s]) {
            old_to_new[s] = (int)kept_seeds.size();
            kept_seeds.push_back(final_seeds[s]);
        }
    }
    int num_kept = (int)kept_seeds.size();
    ROS_INFO("  After merging: %d regions (was %d)", num_kept, num_seeds);

    if(num_kept < 2) {
        ROS_WARN("  Too few regions after merge, fallback to single region");
        std::vector<cv::Mat> fallback(1, mask.clone());
        return fallback;
    }

    // 5. 按种子点在PCA方向上的投影排序, 重编号
    std::vector<std::pair<double, int>> ordered;
    for(size_t i = 0; i < kept_seeds.size(); i++) {
        double pv = (kept_seeds[i].x - cx) * out_vx + (kept_seeds[i].y - cy) * out_vy;
        ordered.push_back({pv, (int)i});
    }
    std::sort(ordered.begin(), ordered.end());

    std::vector<int> remap(num_kept);
    for(int i = 0; i < num_kept; i++)
        remap[ordered[i].second] = i;

    std::vector<cv::Mat> region_masks(num_kept);
    for(int r = 0; r < num_kept; r++)
        region_masks[r] = cv::Mat::zeros(mask.size(), CV_8UC1);

    for(int y = 0; y < h; y++) {
        for(int x = 0; x < w; x++) {
            int lbl = regions.at<int>(y, x);
            if(lbl > 0) {
                int new_id = old_to_new[lbl - 1];
                if(new_id >= 0)
                    region_masks[remap[new_id]].at<uchar>(y, x) = 255;
            }
        }
    }

    return region_masks;
}

// =============== 保存区域划分可视化 ===============
void saveSegmentationImage(const std::string& filename,
                           const cv::Mat& original_map,
                           const std::vector<cv::Mat>& region_masks,
                           const std::vector<int>& region_labels,
                           const cv::Mat& dilated_obs,
                           const std::string& method_name)
{
    cv::Mat vis;
    cv::cvtColor(original_map, vis, cv::COLOR_GRAY2BGR);

    int num_regions = (int)region_masks.size();

    auto hsv2rgb = [](double h, double s, double v) -> cv::Scalar {
        h = fmod(h, 360.0);
        double c = v * s;
        double x = c * (1 - fabs(fmod(h / 60.0, 2) - 1));
        double m = v - c;
        double r, g, b;
        if(h < 60)       { r=c; g=x; b=0; }
        else if(h < 120) { r=x; g=c; b=0; }
        else if(h < 180) { r=0; g=c; b=x; }
        else if(h < 240) { r=0; g=x; b=c; }
        else if(h < 300) { r=x; g=0; b=c; }
        else             { r=c; g=0; b=x; }
        return cv::Scalar(int((b+m)*255), int((g+m)*255), int((r+m)*255));
    };

    std::vector<cv::Scalar> colors(num_regions);
    for(int i = 0; i < num_regions; i++) {
        colors[i] = hsv2rgb(i * 360.0 / num_regions + 15, 0.85, 0.9);
    }

    // 填充每个区域颜色
    for(int r = 0; r < num_regions; r++) {
        for(int y = 0; y < vis.rows; y++) {
            for(int x = 0; x < vis.cols; x++) {
                if(region_masks[r].at<uchar>(y, x)) {
                    vis.at<cv::Vec3b>(y, x) = cv::Vec3b(
                        (uchar)colors[r][0], (uchar)colors[r][1], (uchar)colors[r][2]);
                }
            }
        }
    }

    // 画区域边界
    cv::Mat labels_map = cv::Mat::zeros(original_map.size(), CV_32S);
    for(int r = 0; r < num_regions; r++) {
        for(int y = 0; y < vis.rows; y++) {
            for(int x = 0; x < vis.cols; x++) {
                if(region_masks[r].at<uchar>(y, x)) {
                    labels_map.at<int>(y, x) = r + 1;
                }
            }
        }
    }

    for(int y = 1; y < vis.rows-1; y++) {
        for(int x = 1; x < vis.cols-1; x++) {
            int l = labels_map.at<int>(y, x);
            if(l > 0) {
                if(labels_map.at<int>(y-1, x) != l ||
                   labels_map.at<int>(y+1, x) != l ||
                   labels_map.at<int>(y, x-1) != l ||
                   labels_map.at<int>(y, x+1) != l) {
                    vis.at<cv::Vec3b>(y, x) = cv::Vec3b(255, 255, 255);
                }
            }
        }
    }

    // 障碍物深灰色
    for(int y = 0; y < vis.rows; y++) {
        for(int x = 0; x < vis.cols; x++) {
            if(dilated_obs.at<uchar>(y, x) > 0 && labels_map.at<int>(y, x) == 0) {
                vis.at<cv::Vec3b>(y, x) = cv::Vec3b(40, 40, 40);
            }
        }
    }

    // 文字标注
    cv::putText(vis, method_name + " Segmentation (" + std::to_string(num_regions) + " regions)",
                cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);

    // 在每个区域质心标注编号
    for(int r = 0; r < num_regions; r++) {
        cv::Moments m = cv::moments(region_masks[r], true);
        if(m.m00 > 0) {
            int cx_id = (int)(m.m10 / m.m00);
            int cy_id = (int)(m.m01 / m.m00);
            std::string label = std::to_string(region_labels[r]);
            cv::putText(vis, label, cv::Point(cx_id-8, cy_id+4),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 2);
            cv::putText(vis, label, cv::Point(cx_id-8, cy_id+4),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
        }
    }

    cv::imwrite(filename, vis);
    ROS_INFO("Saved segmentation visualization: %s", filename.c_str());
}

// =============== 可视化 (map.png背景+路径线) ===============
void saveCoverageImage(const std::string& filename,
                       const cv::Mat& original_map,
                       const cv::Mat& safe_mask,
                       const std::vector<cv::Point>& path,
                       const std::string& label,
                       const cv::Scalar& color = cv::Scalar(255, 0, 0))
{
    cv::Mat show_img;
    cv::cvtColor(original_map, show_img, cv::COLOR_GRAY2BGR);

    cv::Mat path_layer = cv::Mat::zeros(original_map.size(), CV_8UC3);
    for(size_t i = 1; i < path.size(); i++)
        cv::line(path_layer, path[i-1], path[i], color, 2);

    for(int y = 0; y < original_map.rows; y++)
        for(int x = 0; x < original_map.cols; x++)
            if(path_layer.at<cv::Vec3b>(y, x)[0] > 0 && safe_mask.at<uchar>(y, x))
                show_img.at<cv::Vec3b>(y, x) = cv::Vec3b((uchar)color[0], (uchar)color[1], (uchar)color[2]);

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

// =============== 获取所有连通域 (过滤小面积) ===============
struct ComponentInfo {
    int label;
    int area;
    cv::Rect bbox;
    cv::Mat mask;
};

std::vector<ComponentInfo> getAllComponents(const cv::Mat& binary, int min_area)
{
    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8);

    std::vector<ComponentInfo> comps;
    for(int i = 1; i < n; i++)
    {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if(area < min_area) continue;

        int left = stats.at<int>(i, cv::CC_STAT_LEFT);
        int top  = stats.at<int>(i, cv::CC_STAT_TOP);
        int width  = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int height = stats.at<int>(i, cv::CC_STAT_HEIGHT);

        cv::Mat component_mask = cv::Mat::zeros(binary.size(), CV_8UC1);
        component_mask.setTo(255, labels == i);

        comps.push_back({i, area, cv::Rect(left, top, width, height), component_mask});
        ROS_INFO("Component %d: area=%d, bbox=(%d,%d,%d,%d)",
                 (int)comps.size(), area, left, top, width, height);
    }
    ROS_INFO("Total valid components (area >= %d): %zu", min_area, comps.size());
    return comps;
}

// =============== HSV 转 Scalar ===============
cv::Scalar hsv2scalar(double h, double s, double v) {
    h = fmod(h, 360.0);
    double c = v * s;
    double x = c * (1 - fabs(fmod(h / 60.0, 2) - 1));
    double m = v - c;
    double r, g, b;
    if(h < 60)       { r=c; g=x; b=0; }
    else if(h < 120) { r=x; g=c; b=0; }
    else if(h < 180) { r=0; g=c; b=x; }
    else if(h < 240) { r=0; g=x; b=c; }
    else if(h < 300) { r=x; g=0; b=c; }
    else             { r=c; g=0; b=x; }
    return cv::Scalar(int((b+m)*255), int((g+m)*255), int((r+m)*255));
}

// ====================== 主函数 ======================
int main(int argc, char** argv)
{
    ros::init(argc, argv, "full_cover_planner");
    ros::NodeHandle nh;

    std::string map_path = ros::package::getPath("map_path_planner") + "/config/map.png";
    std::string out_dir  = ros::package::getPath("map_path_planner") + "/config/";

    // 加载原始地图
    ROS_INFO("Loading map: %s", map_path.c_str());
    cv::Mat map_img = cv::imread(map_path, cv::IMREAD_GRAYSCALE);
    if(map_img.empty()) { ROS_ERROR("Failed to load map!"); return -1; }
    ROS_INFO("Map size: %d x %d", map_img.cols, map_img.rows);

    // 二值化: 自由空间 (像素>=50)
    cv::Mat free_mask;
    cv::threshold(map_img, free_mask, 49, 255, cv::THRESH_BINARY);

    // 获取所有连通域
    std::vector<ComponentInfo> components = getAllComponents(free_mask, MIN_COMPONENT_AREA);

    if(components.empty())
    {
        ROS_WARN("No valid connected components found!");
        return 0;
    }

    // 障碍物膨胀核 (安全距离6栅格)
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                        cv::Size(2*INFLATION+1, 2*INFLATION+1));

    // 障碍物掩码 (黑色像素+膨胀)
    cv::Mat dilated_obs;
    cv::threshold(map_img, dilated_obs, 49, 255, cv::THRESH_BINARY_INV);
    cv::dilate(dilated_obs, dilated_obs, kernel);

    // ========== 对每一个连通域生成覆盖路径 ==========
    int largest_idx = 0;
    int largest_area = 0;
    for(size_t i = 0; i < components.size(); i++) {
        if(components[i].area > largest_area) {
            largest_area = components[i].area;
            largest_idx = (int)i;
        }
    }

    for(size_t ci = 0; ci < components.size(); ci++)
    {
        ROS_INFO("========== Processing component %zu/%zu (area=%d) ==========",
                 ci+1, components.size(), components[ci].area);

        if((int)ci == largest_idx && components[ci].area > 5000)
        {
            // ===== 最大连通域: BCD区域分解 =====
            ROS_INFO("Largest component -> BCD decomposition");

            double vx, vy;
            std::vector<cv::Mat> region_masks = segmentByBCD(
                components[ci].mask, vx, vy);

            int num_regions = (int)region_masks.size();

            // 保存区域划分可视化
            std::vector<int> region_labels(num_regions);
            for(int r = 0; r < num_regions; r++) region_labels[r] = r + 1;
            saveSegmentationImage(out_dir + "bcd_segmentation.png", map_img,
                                  region_masks, region_labels, dilated_obs, "BCD");

            // 对每个区域生成覆盖路径
            for(int r = 0; r < num_regions; r++)
            {
                ROS_INFO("  --- BCD Cell %d/%d ---", r+1, num_regions);

                cv::Mat region_safe = region_masks[r].clone();
                region_safe.setTo(0, dilated_obs);
                // 提取最大连通分量, 确保路径连通性
                {
                    cv::Mat cc_labels, cc_stats, cc_centroids;
                    int n_cc = cv::connectedComponentsWithStats(region_safe, cc_labels, cc_stats, cc_centroids, 4);
                    if(n_cc > 2) {
                        int max_cc = 1, max_cc_area = 0;
                        for(int ci = 1; ci < n_cc; ci++) {
                            int a = cc_stats.at<int>(ci, cv::CC_STAT_AREA);
                            if(a > max_cc_area) { max_cc_area = a; max_cc = ci; }
                        }
                        cv::Mat largest;
                        cv::compare(cc_labels, max_cc, largest, cv::CMP_EQ);
                        largest.convertTo(region_safe, CV_8UC1);
                        ROS_INFO("  Cell %d has %d components (4-conn), keeping largest (%d px)", r+1, n_cc-1, max_cc_area);
                    }
                }
                int region_safe_total = cv::countNonZero(region_safe);
                if(region_safe_total < MIN_COMPONENT_AREA) {
                    ROS_WARN("  Cell %d safe area too small (%d), skip.", r+1, region_safe_total);
                    continue;
                }
                ROS_INFO("  Cell %d safe cells: %d", r+1, region_safe_total);

                cv::Scalar region_color = hsv2scalar(r * 360.0 / num_regions + 15, 0.85, 0.9);

                char prefix[64];
                snprintf(prefix, sizeof(prefix), "comp%zu_cell%d", ci+1, r+1);

                // 弓字型
                ROS_INFO("  Planning boustrophedon for cell %d...", r+1);
                auto bous_path = planBoustrophedon(region_safe);
                if(!bous_path.empty()) {
                    char fname[256];
                    snprintf(fname, sizeof(fname), "%s%s_gong_cover_img.png", out_dir.c_str(), prefix);
                    char label[128];
                    snprintf(label, sizeof(label), "Cell%d Boustrophedon", r+1);
                    saveCoverageImage(fname, map_img, region_safe, bous_path, label, region_color);

                    snprintf(fname, sizeof(fname), "%s%s_gong_cover.txt", out_dir.c_str(), prefix);
                    savePathTxt(fname, bous_path, map_img.rows);
                } else {
                    ROS_WARN("  Boustrophedon path empty for cell %d!", r+1);
                }

                // 回字形
                ROS_INFO("  Planning spiral for cell %d...", r+1);
                auto spiral_path = planSpiral(region_safe);
                if(!spiral_path.empty()) {
                    char fname[256];
                    snprintf(fname, sizeof(fname), "%s%s_hui_cover_img.png", out_dir.c_str(), prefix);
                    char label[128];
                    snprintf(label, sizeof(label), "Cell%d Spiral", r+1);
                    saveCoverageImage(fname, map_img, region_safe, spiral_path, label, region_color);

                    snprintf(fname, sizeof(fname), "%s%s_hui_cover.txt", out_dir.c_str(), prefix);
                    savePathTxt(fname, spiral_path, map_img.rows);
                } else {
                    ROS_WARN("  Spiral path empty for cell %d!", r+1);
                }
            }
        }
        else
        {
            // ===== 小连通域: 整体生成覆盖路径 =====
            cv::Mat safe_mask = components[ci].mask.clone();
            safe_mask.setTo(0, dilated_obs);
            // 提取最大连通分量
            {
                cv::Mat cc_labels, cc_stats, cc_centroids;
                int n_cc = cv::connectedComponentsWithStats(safe_mask, cc_labels, cc_stats, cc_centroids, 4);
                if(n_cc > 2) {
                    int max_cc = 1, max_cc_area = 0;
                    for(int ci2 = 1; ci2 < n_cc; ci2++) {
                        int a = cc_stats.at<int>(ci2, cv::CC_STAT_AREA);
                        if(a > max_cc_area) { max_cc_area = a; max_cc = ci2; }
                    }
                    cv::Mat largest;
                    cv::compare(cc_labels, max_cc, largest, cv::CMP_EQ);
                    largest.convertTo(safe_mask, CV_8UC1);
                }
            }

            int safe_total = cv::countNonZero(safe_mask);
            ROS_INFO("Component %zu safe cells: %d / %d", ci+1, safe_total, components[ci].area);
            if(safe_total < MIN_COMPONENT_AREA)
            {
                ROS_WARN("Component %zu too small after obstacle inflation, skip.", ci+1);
                continue;
            }

            char prefix[32];
            snprintf(prefix, sizeof(prefix), "comp%zu", ci+1);

            // 弓字型
            ROS_INFO("Planning boustrophedon for component %zu...", ci+1);
            auto bous_path = planBoustrophedon(safe_mask);
            if(!bous_path.empty())
            {
                char fname[256];
                snprintf(fname, sizeof(fname), "%s%s_gong_cover_img.png", out_dir.c_str(), prefix);
                char label[64];
                snprintf(label, sizeof(label), "Component%zu Boustrophedon", ci+1);
                saveCoverageImage(fname, map_img, safe_mask, bous_path, label);

                snprintf(fname, sizeof(fname), "%s%s_gong_cover.txt", out_dir.c_str(), prefix);
                savePathTxt(fname, bous_path, map_img.rows);
            }

            // 回字形
            ROS_INFO("Planning spiral for component %zu...", ci+1);
            auto spiral_path = planSpiral(safe_mask);
            if(!spiral_path.empty())
            {
                char fname[256];
                snprintf(fname, sizeof(fname), "%s%s_hui_cover_img.png", out_dir.c_str(), prefix);
                char label[64];
                snprintf(label, sizeof(label), "Component%zu Spiral", ci+1);
                saveCoverageImage(fname, map_img, safe_mask, spiral_path, label);

                snprintf(fname, sizeof(fname), "%s%s_hui_cover.txt", out_dir.c_str(), prefix);
                savePathTxt(fname, spiral_path, map_img.rows);
            }
        }
    }

    // === 总览图 ===
    cv::Mat overview;
    cv::cvtColor(map_img, overview, cv::COLOR_GRAY2BGR);

    if(largest_area > 5000)
    {
        double vx, vy;
        std::vector<cv::Mat> region_masks = segmentByBCD(
            components[largest_idx].mask, vx, vy);
        int num_regions = (int)region_masks.size();

        for(int r = 0; r < num_regions; r++)
        {
            cv::Mat region_safe = region_masks[r].clone();
            region_safe.setTo(0, dilated_obs);
            // 提取最大连通分量
            {
                cv::Mat cc_labels, cc_stats, cc_centroids;
                int n_cc = cv::connectedComponentsWithStats(region_safe, cc_labels, cc_stats, cc_centroids, 4);
                if(n_cc > 2) {
                    int max_cc = 1, max_cc_area = 0;
                    for(int ci = 1; ci < n_cc; ci++) {
                        int a = cc_stats.at<int>(ci, cv::CC_STAT_AREA);
                        if(a > max_cc_area) { max_cc_area = a; max_cc = ci; }
                    }
                    cv::Mat largest;
                    cv::compare(cc_labels, max_cc, largest, cv::CMP_EQ);
                    largest.convertTo(region_safe, CV_8UC1);
                }
            }
            if(cv::countNonZero(region_safe) < MIN_COMPONENT_AREA) continue;

            cv::Scalar c = hsv2scalar(r * 360.0 / num_regions + 15, 0.85, 0.9);
            auto bous = planBoustrophedon(region_safe);
            for(size_t i = 1; i < bous.size(); i++)
                cv::line(overview, bous[i-1], bous[i], c, 1);
            if(!bous.empty())
                cv::circle(overview, bous.front(), 3, c, -1);
        }
    }

    cv::imwrite(out_dir + "all_components_coverage.png", overview);
    ROS_INFO("Saved overview: all_components_coverage.png");

    ROS_INFO("=== Full coverage planning done! ===");
    return 0;
}
