#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import json

class CameraCalibrationNode:
    def __init__(self):
        # 初始化ROS节点
        rospy.init_node('intrinsic_calibration_node', anonymous=True)
        
        # 创建cv_bridge对象
        self.bridge = CvBridge()
        
        # 当前图像
        self.current_image = None
        self.camera_info_received = False
        
        # 订阅相机信息话题
        self.camera_info_sub = rospy.Subscriber(
            '/camera/color/camera_info', 
            CameraInfo, 
            self.camera_info_callback
        )
        
        # 订阅图像话题
        self.image_sub = rospy.Subscriber(
            '/camera/color/image_raw', 
            Image, 
            self.image_callback
        )
        
        rospy.loginfo("相机标定节点已启动")
        rospy.loginfo("等待相机信息和图像数据...")
        
    def camera_info_callback(self, msg):
        """处理相机信息回调"""
        if not self.camera_info_received:
            rospy.loginfo("\n" + "="*50)
            rospy.loginfo("相机信息已接收:")
            rospy.loginfo("="*50)
            
            # 创建相机信息字典
            camera_info_dict = {
                "header": {
                    "seq": msg.header.seq,
                    "stamp": {
                        "sec": msg.header.stamp.secs,
                        "nsec": msg.header.stamp.nsecs
                    },
                    "frame_id": msg.header.frame_id
                },
                "height": msg.height,
                "width": msg.width,
                "distortion_model": msg.distortion_model,
                "D": list(msg.D) if msg.D else [None] * 5,
                "K": list(msg.K) if msg.K else [None] * 9,
                "R": list(msg.R) if msg.R else [None] * 9,
                "P": list(msg.P) if msg.P else [None] * 12,
                "binning_x": msg.binning_x,
                "binning_y": msg.binning_y,
                "roi": {
                    "x_offset": msg.roi.x_offset,
                    "y_offset": msg.roi.y_offset,
                    "height": msg.roi.height,
                    "width": msg.roi.width,
                    "do_rectify": msg.roi.do_rectify
                }
            }
            
            # 格式化打印JSON
            print(json.dumps(camera_info_dict, indent=2))
            
            rospy.loginfo("="*50)
            rospy.loginfo(f"图像尺寸: {msg.width} x {msg.height}")
            rospy.loginfo(f"畸变模型: {msg.distortion_model}")
            rospy.loginfo("="*50)
            
            self.camera_info_received = True
    
    def image_callback(self, msg):
        """处理图像回调"""
        try:
            # 将ROS图像消息转换为OpenCV格式
            self.current_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logerr(f"图像转换失败: {e}")
    
    def run_gui(self):
        """运行GUI主循环"""
        rospy.loginfo("启动GUI显示...")
        
        # 创建窗口
        cv2.namedWindow("Camera Calibration", cv2.WINDOW_AUTOSIZE)
        
        # 设置循环频率
        rate = rospy.Rate(30)  # 30 FPS
        
        while not rospy.is_shutdown():
            if self.current_image is not None:
                # 复制图像用于显示
                display_image = self.current_image.copy()
                
                # 在图像上添加状态信息
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(display_image, "Camera Calibration Node", 
                           (10, 30), font, 0.7, (0, 255, 0), 2)
                cv2.putText(display_image, "Press 'q' or ESC to quit", 
                           (10, display_image.shape[0] - 10), font, 0.5, (255, 255, 255), 1)
                
                # 显示图像
                cv2.imshow("Camera Calibration", display_image)
            else:
                # 如果没有图像，显示等待信息
                waiting_image = np.zeros((480, 640, 3), dtype=np.uint8)
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(waiting_image, "Waiting for camera image...", 
                           (150, 240), font, 0.8, (255, 255, 255), 2)
                cv2.imshow("Camera Calibration", waiting_image)
            
            # 处理按键
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):  # ESC或q键退出
                rospy.loginfo("用户请求退出")
                break
            
            # 处理ROS回调
            try:
                rate.sleep()
            except rospy.ROSInterruptException:
                break
        
        # 清理资源
        cv2.destroyAllWindows()
        rospy.loginfo("GUI已关闭")

def main():
    try:
        # 创建节点实例
        node = CameraCalibrationNode()
        
        # 等待一下确保订阅建立
        rospy.sleep(1.0)
        
        # 运行GUI
        node.run_gui()
        
    except rospy.ROSInterruptException:
        rospy.loginfo("节点被中断")
    except Exception as e:
        rospy.logerr(f"节点运行出错: {e}")
    finally:
        rospy.loginfo("相机标定节点已退出")

if __name__ == '__main__':
    main()