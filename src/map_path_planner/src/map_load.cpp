#include <ros/ros.h>
#include <ros/package.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <nav_msgs/OccupancyGrid.h>
#include <string>

int main(int argc, char **argv)
{
    ros::init(argc, argv, "map_load");
    ros::NodeHandle nh;

    // 图像发布器
    image_transport::ImageTransport it(nh);
    image_transport::Publisher map_pub = it.advertise("/map_image_raw", 1);

    // OccupancyGrid发布器 (供rviz Map显示使用)
    ros::Publisher og_pub = nh.advertise<nav_msgs::OccupancyGrid>("/map", 1, true);

    // 地图图片路径
    std::string map_path = ros::package::getPath("map_path_planner") + "/config/map.png";
    ROS_INFO("Load map file: %s", map_path.c_str());

    cv::Mat map_img = cv::imread(map_path, cv::IMREAD_GRAYSCALE);
    if (map_img.empty())
    {
        ROS_ERROR("Failed to load map.png! Check file path!");
        return -1;
    }
    ROS_INFO("Map size: width=%d, height=%d", map_img.cols, map_img.rows);

    // 转换灰度图为OccupancyGrid (像素>=50→free=0, 像素<50→occ=100)
    nav_msgs::OccupancyGrid og_msg;
    og_msg.header.frame_id = "map";
    og_msg.info.resolution = nh.param("resolution", 0.05);  // 默认0.05米/像素
    og_msg.info.width  = map_img.cols;
    og_msg.info.height = map_img.rows;
    og_msg.info.origin.position.x = 0;
    og_msg.info.origin.position.y = 0;
    og_msg.info.origin.position.z = 0;
    og_msg.info.origin.orientation.w = 1.0;

    int grid_size = map_img.rows * map_img.cols;
    og_msg.data.resize(grid_size);
    for(int y = 0; y < map_img.rows; y++)
    {
        int og_y = map_img.rows - 1 - y;  // OpenCV y=0在顶部, OG y=0在底部, 需翻转
        for(int x = 0; x < map_img.cols; x++)
        {
            int idx = og_y * map_img.cols + x;
            og_msg.data[idx] = (map_img.at<uchar>(y, x) < 50) ? 100 : 0;
        }
    }

    ros::Rate rate(1); // 1Hz发布地图
    while (ros::ok())
    {
        // OpenCV Mat 转 ROS ImageMsg
        cv_bridge::CvImage cv_img;
        cv_img.header.stamp = ros::Time::now();
        cv_img.header.frame_id = "map";
        cv_img.encoding = "mono8";
        cv_img.image = map_img.clone();

        sensor_msgs::ImagePtr msg = cv_img.toImageMsg();
        map_pub.publish(msg);

        // 更新并发布OccupancyGrid (时间戳)
        og_msg.header.stamp = ros::Time::now();
        og_pub.publish(og_msg);

        ros::spinOnce();
        rate.sleep();
    }
    return 0;
}