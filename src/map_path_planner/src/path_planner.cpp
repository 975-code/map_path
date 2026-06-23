#include <ros/ros.h>
#include <ros/package.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <nav_msgs/Path.h>
#include <geometry_msgs/PoseArray.h>
#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/PoseWithCovarianceStamped.h>
#include <vector>
#include <queue>
#include <string>
#include <cmath>
#include <algorithm>
#include <deque>

// A*栅格节点结构体
struct GridNode
{
    int x, y;
    double g, h, f;
    GridNode* parent;
    GridNode(int x_, int y_) : x(x_), y(y_), g(0), h(0), f(0), parent(nullptr) {}
};

// A*启发函数 曼哈顿距离
double calcHeuristic(int x1, int y1, int x2, int y2)
{
    return abs(x1 - x2) + abs(y1 - y2);
}

// A*路径规划函数 (inflation: 障碍物膨胀栅格数)
std::vector<cv::Point> aStarPlan(cv::Mat& map, cv::Point start, cv::Point goal, int inflation = 6)
{
    std::vector<cv::Point> path;
    int w = map.cols;
    int h = map.rows;

    // 创建膨胀障碍物掩码: 每个障碍物向外扩张inflation个栅格
    cv::Mat obs_mask;
    cv::threshold(map, obs_mask, 49, 255, cv::THRESH_BINARY_INV);
    if(inflation > 0)
    {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE,
            cv::Size(2*inflation+1, 2*inflation+1));
        cv::dilate(obs_mask, obs_mask, kernel);
    }

    // 起终点先检查原图是否在自由空间
    if(map.at<uchar>(start.y, start.x) < 50 || map.at<uchar>(goal.y, goal.x) < 50)
    {
        ROS_ERROR("Start or Goal is obstacle!");
        return path;
    }

    // 把起终点在膨胀掩码中标记为可通行(确保A*能从起点出发、到达终点)
    obs_mask.at<uchar>(start.y, start.x) = 0;
    obs_mask.at<uchar>(goal.y,  goal.x)  = 0;

    // 障碍判定(使用膨胀后的掩码)
    auto isObs = [&](int x, int y)
    {
        if(x<0 || y<0 || x>=w || y>=h) return true;
        return obs_mask.at<uchar>(y, x) > 0;
    };

    // 8邻域
    std::vector<cv::Point> dirs = {{-1,0},{1,0},{0,-1},{0,1},{-1,-1},{-1,1},{1,-1},{1,1}};
    std::vector<std::vector<bool>> closed(h, std::vector<bool>(w, false));

    // 优先队列 f值最小优先
    auto cmp = [](GridNode* a, GridNode* b){return a->f > b->f;};
    std::priority_queue<GridNode*, std::vector<GridNode*>, decltype(cmp)> open(cmp);

    GridNode* start_node = new GridNode(start.x, start.y);
    start_node->h = calcHeuristic(start.x, start.y, goal.x, goal.y);
    start_node->f = start_node->h;
    open.push(start_node);

    bool find = false;
    GridNode* res_node = nullptr;

    while(!open.empty() && ros::ok())
    {
        GridNode* cur = open.top();
        open.pop();

        if(cur->x == goal.x && cur->y == goal.y)    // 到达终点
        {
            res_node = cur;
            find = true;
            break;
        }
        if(closed[cur->y][cur->x]) continue;        // 已访问
        closed[cur->y][cur->x] = true;

        for(auto& d : dirs)
        {
            int nx = cur->x + d.x;
            int ny = cur->y + d.y;
            if(isObs(nx, ny) || closed[ny][nx]) continue;    // 障碍物或已访问

            double step_cost = (d.x!=0 && d.y!=0) ? 1.414 : 1.0;     // 对角线成本为1.414，直线成本为1.0
            double new_g = cur->g + step_cost;  // 计算新路径成本
            GridNode* n = new GridNode(nx, ny);     // 创建新节点
            n->g = new_g;    // 计算新路径成本
            n->h = calcHeuristic(nx, ny, goal.x, goal.y);    // 计算启发函数值
            n->f = n->g + n->h;  // 计算f值
            n->parent = cur;     // 记录父节点
            open.push(n);    // 加入优先队列
        }
    }

    // 回溯路径
    if(find && res_node != nullptr)
    {
        GridNode* p = res_node;
        while(p != nullptr)
        {
            path.emplace_back(p->x, p->y);
            p = p->parent;
        }
        std::reverse(path.begin(), path.end());
    }

    // 释放内存
    while(!open.empty()) delete open.top(), open.pop();

    // === 路径平滑: 基于视线(Line-of-Sight)去除冗余拐点 ===
    if(path.size() > 2)
    {
        std::vector<cv::Point> smoothed;
        smoothed.push_back(path[0]);

        auto isLineFree = [&](int x1, int y1, int x2, int y2) -> bool
        {
            int dx = abs(x2 - x1), dy = -abs(y2 - y1);
            int sx = (x1 < x2) ? 1 : -1;
            int sy = (y1 < y2) ? 1 : -1;
            int err = dx + dy;
            int cx = x1, cy = y1;
            while(!(cx == x2 && cy == y2))
            {
                if(cx < 0 || cy < 0 || cx >= w || cy >= h) return false;
                if(obs_mask.at<uchar>(cy, cx) > 0) return false;
                int e2 = 2 * err;
                if(e2 >= dy) { err += dy; cx += sx; }
                if(e2 <= dx) { err += dx; cy += sy; }
            }
            return obs_mask.at<uchar>(y2, x2) == 0;
        };

        size_t cur = 0;
        while(cur < path.size() - 1)
        {
            bool connected = false;
            for(size_t next = path.size() - 1; next > cur; next--)
            {
                if(isLineFree(path[cur].x, path[cur].y, path[next].x, path[next].y))
                {
                    smoothed.push_back(path[next]);
                    cur = next;
                    connected = true;
                    break;
                }
            }
            if(!connected) { cur++; }  // 安全退路: 步进一个点
        }

        if(smoothed.size() >= 2 && smoothed.size() < path.size())
        {
            ROS_INFO("Path smoothed: %zu -> %zu waypoints", path.size(), smoothed.size());
            path = smoothed;
        }
    }

    return path;
}

// 全局变量
cv::Mat g_map;
ros::Publisher g_path_pub;
ros::NodeHandle* g_nh = nullptr;
double g_resolution = 0.05;
std::string save_img_path;

// RViz交互起终点 (Pose Estimate → start, Nav Goal → goal)
cv::Point g_start_pt(-1, -1);
cv::Point g_goal_pt(-1, -1);
bool g_start_set = false;
bool g_goal_set = false;
bool g_map_ready = false;

// BFS查找最近的可通行点, 避免吸附到孤立像素簇
cv::Point findNearestFree(cv::Mat& map, cv::Point p)
{
    int w = map.cols;
    int h = map.rows;
    if(p.x >= 0 && p.x < w && p.y >= 0 && p.y < h && map.at<uchar>(p.y, p.x) >= 50)
        return p;

    // 检查一个点是否在足够大的可通行区域中（避免孤立小簇）
    auto isInLargestRegion = [&](int x, int y) -> bool
    {
        // 统计5x5邻域内的自由像素数
        int free_count = 0;
        int total = 0;
        for(int dy = -2; dy <= 2; dy++)
        {
            for(int dx = -2; dx <= 2; dx++)
            {
                int nx = x + dx;
                int ny = y + dy;
                if(nx >= 0 && ny >= 0 && nx < w && ny < h)
                {
                    total++;
                    if(map.at<uchar>(ny, nx) >= 50)
                        free_count++;
                }
            }
        }
        // 至少需要25邻域中60%以上是自由空间
        return total > 0 && (free_count * 1.0 / total) >= 0.6;
    };

    std::vector<std::vector<bool>> visited(h, std::vector<bool>(w, false));
    std::deque<cv::Point> queue;
    queue.push_back(p);
    if(p.x >= 0 && p.x < w && p.y >= 0 && p.y < h)
        visited[p.y][p.x] = true;

    std::vector<cv::Point> dirs = {{-1,0},{1,0},{0,-1},{0,1},{-1,-1},{-1,1},{1,-1},{1,1}};
    while(!queue.empty())
    {
        cv::Point cur = queue.front();
        queue.pop_front();
        for(auto& d : dirs)
        {
            int nx = cur.x + d.x;
            int ny = cur.y + d.y;
            if(nx < 0 || ny < 0 || nx >= w || ny >= h || visited[ny][nx])
                continue;
            visited[ny][nx] = true;
            if(map.at<uchar>(ny, nx) >= 50 && isInLargestRegion(nx, ny))
                return cv::Point(nx, ny);
            queue.push_back(cv::Point(nx, ny));
        }
    }
    // 找不到大区域，回退到任意自由点
    visited.assign(h, std::vector<bool>(w, false));
    queue.clear();
    queue.push_back(p);
    if(p.x >= 0 && p.x < w && p.y >= 0 && p.y < h)
        visited[p.y][p.x] = true;
    while(!queue.empty())
    {
        cv::Point cur = queue.front();
        queue.pop_front();
        for(auto& d : dirs)
        {
            int nx = cur.x + d.x;
            int ny = cur.y + d.y;
            if(nx < 0 || ny < 0 || nx >= w || ny >= h || visited[ny][nx])
                continue;
            visited[ny][nx] = true;
            if(map.at<uchar>(ny, nx) >= 50)
                return cv::Point(nx, ny);
            queue.push_back(cv::Point(nx, ny));
        }
    }
    return p;
}

// 前向声明
void tryPlanPath();

// =============== RViz交互回调 ===============
// Pose Estimate (2D Pose Estimate) → 起点
void initialPoseCallback(const geometry_msgs::PoseWithCovarianceStampedConstPtr& msg)
{
    if(g_map.empty()) { ROS_WARN("Map not ready yet"); return; }

    int map_h = g_map.rows;
    double x_w = msg->pose.pose.position.x;
    double y_w = msg->pose.pose.position.y;

    // 世界坐标 → 像素坐标 (垂直翻转)
    int px = (int)(x_w / g_resolution);
    int py = map_h - 1 - (int)(y_w / g_resolution);

    // 检查是否在地图范围内
    if(px < 0 || py < 0 || px >= g_map.cols || py >= g_map.rows)
    {
        ROS_WARN("Pose Estimate outside map: (%.2f, %.2f) -> (%d, %d)", x_w, y_w, px, py);
        return;
    }

    ROS_INFO("Pose Estimate received: world(%.2f, %.2f) -> pixel(%d, %d)", x_w, y_w, px, py);
    g_start_pt = cv::Point(px, py);
    g_start_set = true;

    // 如果终点也已设置, 触发规划
    if(g_goal_set) tryPlanPath();
}

// Nav Goal (2D Nav Goal) → 终点
void goalCallback(const geometry_msgs::PoseStampedConstPtr& msg)
{
    if(g_map.empty()) { ROS_WARN("Map not ready yet"); return; }

    int map_h = g_map.rows;
    double x_w = msg->pose.position.x;
    double y_w = msg->pose.position.y;

    // 世界坐标 → 像素坐标 (垂直翻转)
    int px = (int)(x_w / g_resolution);
    int py = map_h - 1 - (int)(y_w / g_resolution);

    if(px < 0 || py < 0 || px >= g_map.cols || py >= g_map.rows)
    {
        ROS_WARN("Nav Goal outside map: (%.2f, %.2f) -> (%d, %d)", x_w, y_w, px, py);
        return;
    }

    ROS_INFO("Nav Goal received: world(%.2f, %.2f) -> pixel(%d, %d)", x_w, y_w, px, py);
    g_goal_pt = cv::Point(px, py);
    g_goal_set = true;

    // 如果起点也已设置, 触发规划
    if(g_start_set) tryPlanPath();
}

// =============== 执行A*规划并发布 ===============
void tryPlanPath()
{
    if(g_map.empty() || !g_start_set || !g_goal_set) return;

    cv::Point start = g_start_pt;
    cv::Point goal  = g_goal_pt;

    ROS_INFO("Planning path: start(%d,%d) -> goal(%d,%d)", start.x, start.y, goal.x, goal.y);

    // 自动纠偏: 若起终点落在障碍物上, 吸附到最近的可通行点
    cv::Point start_fixed = findNearestFree(g_map, start);
    cv::Point goal_fixed  = findNearestFree(g_map, goal);
    if(start_fixed.x != start.x || start_fixed.y != start.y)
    {
        ROS_WARN("Start (%d,%d) is obstacle, snapped to (%d,%d)", start.x, start.y, start_fixed.x, start_fixed.y);
        start = start_fixed;
        g_start_pt = start;
    }
    if(goal_fixed.x != goal.x || goal_fixed.y != goal.y)
    {
        ROS_WARN("Goal (%d,%d) is obstacle, snapped to (%d,%d)", goal.x, goal.y, goal_fixed.x, goal_fixed.y);
        goal = goal_fixed;
        g_goal_pt = goal;
    }

    // A*规划
    std::vector<cv::Point> path_pts = aStarPlan(g_map, start, goal);
    if(path_pts.empty())
    {
        ROS_WARN("No valid path!");
        return;
    }
    ROS_INFO("Path found: %zu waypoints", path_pts.size());

    // 保存路径图
    cv::Mat show_img;
    cv::cvtColor(g_map, show_img, cv::COLOR_GRAY2BGR);
    for(size_t i=1; i<path_pts.size(); i++)
        cv::line(show_img, path_pts[i-1], path_pts[i], cv::Scalar(255, 0, 0), 2);
    cv::circle(show_img, start, 5, cv::Scalar(0,255,0), -1);
    cv::circle(show_img, goal,  5, cv::Scalar(0,0,255), -1);
    cv::imwrite(save_img_path, show_img);
    ROS_INFO("Saved path image: %s", save_img_path.c_str());

    // 发布 /path 话题
    double res = g_resolution;
    int map_h = g_map.rows;
    nav_msgs::Path path_msg;
    path_msg.header.stamp = ros::Time::now();
    path_msg.header.frame_id = "map";
    for(size_t i = 0; i < path_pts.size(); i++)
    {
        geometry_msgs::PoseStamped ps;
        ps.header = path_msg.header;
        ps.pose.position.x =  path_pts[i].x * res;
        ps.pose.position.y =  (map_h - 1 - path_pts[i].y) * res;
        ps.pose.position.z =  0;

        double yaw = 0;
        if(i + 1 < path_pts.size())
        {
            double dx = (path_pts[i+1].x - path_pts[i].x) * res;
            double dy = -((path_pts[i+1].y - path_pts[i].y) * res);
            yaw = atan2(dy, dx);
        }
        else if(i > 0)
        {
            double dx = (path_pts[i].x - path_pts[i-1].x) * res;
            double dy = -((path_pts[i].y - path_pts[i-1].y) * res);
            yaw = atan2(dy, dx);
        }
        ps.pose.orientation.w = cos(yaw * 0.5);
        ps.pose.orientation.z = sin(yaw * 0.5);
        ps.pose.orientation.x = 0;
        ps.pose.orientation.y = 0;
        path_msg.poses.push_back(ps);
    }
    g_path_pub.publish(path_msg);
}

// /map_image_raw图像回调 — 仅保存地图, 不再含起终点参数
void mapCallback(const sensor_msgs::ImageConstPtr& msg)
{
    try
    {
        g_map = cv_bridge::toCvCopy(msg, "mono8")->image;
    }
    catch(cv_bridge::Exception& e)
    {
        ROS_ERROR("cv_bridge error: %s", e.what());
        return;
    }
    ROS_INFO("Map updated: %d x %d", g_map.cols, g_map.rows);
    g_map_ready = true;

    // 如果起终点已设置 (用户在启动前通过RViz点击), 触发规划
    if(g_start_set && g_goal_set)
        tryPlanPath();
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "path_planner");
    ros::NodeHandle nh;
    g_nh = &nh;

    g_resolution = nh.param("resolution", 0.05);
    save_img_path = ros::package::getPath("map_path_planner") + "/config/path_result.png";

    // 订阅地图图像
    image_transport::ImageTransport it(nh);
    image_transport::Subscriber map_sub = it.subscribe("/map_image_raw", 1, mapCallback);

    // 订阅RViz交互: Pose Estimate → 起点, Nav Goal → 终点
    ros::Subscriber init_pose_sub = nh.subscribe("/initialpose", 1, initialPoseCallback);
    ros::Subscriber goal_sub      = nh.subscribe("/move_base_simple/goal", 1, goalCallback);

    // 发布路径
    g_path_pub = nh.advertise<nav_msgs::Path>("/path", 1);

    ROS_INFO("path_planner node started.");
    ROS_INFO("  Pose Estimate → start point");
    ROS_INFO("  Nav Goal     → goal point");
    ROS_INFO("  Waiting for /map_image_raw...");
    ros::spin();
    return 0;
}