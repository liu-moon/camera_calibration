#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import json
import os
from datetime import datetime
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import yaml

class IntrinsicCalibrationNode:
    def __init__(self):
        rospy.init_node('intrinsic_calibration_node', anonymous=True)
        
        # 初始化CV Bridge
        self.bridge = CvBridge()
        
        # 获取参数 - 修复参数解析
        pattern_size_param = rospy.get_param('~pattern_size', '[9, 6]')
        if isinstance(pattern_size_param, str):
            # 解析字符串格式的参数
            import ast
            try:
                pattern_size_list = ast.literal_eval(pattern_size_param)
                self.pattern_size = tuple(pattern_size_list)
            except:
                rospy.logwarn("无法解析pattern_size参数，使用默认值 (9, 6)")
                self.pattern_size = (9, 6)
        elif isinstance(pattern_size_param, list):
            self.pattern_size = tuple(pattern_size_param)
        else:
            self.pattern_size = (9, 6)
            
        self.square_size = rospy.get_param('~square_size', 25.0)
        
        rospy.loginfo(f"标定板参数: 内部角点 {self.pattern_size}, 格子尺寸 {self.square_size}mm")
        
        # 状态变量
        self.current_image = None
        self.camera_info = None
        self.calibration_images = []
        self.calibration_points = []
        self.camera_matrix = None
        self.dist_coeffs = None
        self.calibrated = False
        self.show_undistorted = False
        self.chessboard_detected = False
        self.current_corners = None
        
        # 准备标定用的3D点
        self.prepare_object_points()
        
        # 订阅话题
        self.image_sub = rospy.Subscriber('/camera/color/image_raw', Image, self.image_callback)
        self.info_sub = rospy.Subscriber('/camera/color/camera_info', CameraInfo, self.camera_info_callback)
        
        # 创建保存目录
        self.save_dir = os.path.expanduser("~/camera_calibration_results")
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        
        rospy.loginfo("相机内参标定节点已启动")
        rospy.loginfo("操作说明:")
        rospy.loginfo("  空格键: 捕获标定图像")
        rospy.loginfo("  C键: 执行标定")
        rospy.loginfo("  A键: 切换显示原图/去畸变图像")
        rospy.loginfo("  S键: 保存标定结果")
        rospy.loginfo("  Q/ESC键: 退出")
        
    def prepare_object_points(self):
        """准备标定用的3D物理坐标点"""
        self.objp = np.zeros((self.pattern_size[0] * self.pattern_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:self.pattern_size[0], 0:self.pattern_size[1]].T.reshape(-1, 2)
        self.objp *= self.square_size
        
    def camera_info_callback(self, msg):
        """相机信息回调函数"""
        self.camera_info = msg
        
    def image_callback(self, msg):
        """图像回调函数"""
        try:
            # 转换图像格式
            self.current_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # 检测棋盘格
            self.detect_chessboard()
            
            # 显示图像
            self.display_image()
            
        except Exception as e:
            rospy.logerr(f"图像转换失败: {e}")
    
    def detect_chessboard(self):
        """检测棋盘格角点"""
        if self.current_image is None:
            return
            
        gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
        
        # 检测棋盘格角点
        ret, corners = cv2.findChessboardCorners(gray, self.pattern_size, None)
        
        self.chessboard_detected = ret
        if ret:
            # 亚像素精度优化
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            self.current_corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        else:
            self.current_corners = None
    
    def capture_calibration_image(self):
        """捕获标定图像"""
        if not self.chessboard_detected or self.current_corners is None:
            rospy.logwarn("未检测到棋盘格，无法捕获图像")
            return False
            
        # 保存图像和角点
        self.calibration_images.append(self.current_image.copy())
        self.calibration_points.append(self.current_corners)
        
        rospy.loginfo(f"已捕获第 {len(self.calibration_images)} 张标定图像")
        return True
    
    def calibrate_camera(self):
        """执行相机标定"""
        if len(self.calibration_images) < 5:
            rospy.logwarn(f"标定图像数量不足，当前 {len(self.calibration_images)} 张，建议至少 5 张")
            return False
            
        rospy.loginfo("开始相机标定...")
        
        # 准备标定数据
        object_points = [self.objp for _ in range(len(self.calibration_images))]
        image_points = self.calibration_points
        
        if self.current_image is not None:
            gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
            image_size = gray.shape[::-1]
        else:
            rospy.logerr("无法获取图像尺寸")
            return False
        
        try:
            # 执行标定
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
                object_points, image_points, image_size, None, None)
            
            if ret:
                self.camera_matrix = camera_matrix
                self.dist_coeffs = dist_coeffs
                self.calibrated = True
                
                # 计算重投影误差
                total_error = 0
                for i in range(len(object_points)):
                    projected_points, _ = cv2.projectPoints(
                        object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
                    error = cv2.norm(image_points[i], projected_points, cv2.NORM_L2) / len(projected_points)
                    total_error += error
                
                mean_error = total_error / len(object_points)
                
                rospy.loginfo(f"标定成功！重投影误差: {mean_error:.3f} 像素")
                rospy.loginfo("相机内参矩阵:")
                rospy.loginfo(f"\n{camera_matrix}")
                rospy.loginfo("畸变系数:")
                rospy.loginfo(f"{dist_coeffs.ravel()}")
                
                return True
            else:
                rospy.logerr("标定失败")
                return False
                
        except Exception as e:
            rospy.logerr(f"标定过程中发生错误: {e}")
            return False
    
    def save_calibration_results(self):
        """保存标定结果"""
        if not self.calibrated:
            rospy.logwarn("尚未完成标定，无法保存结果")
            return False
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"camera_calibration_{timestamp}.yaml"
        filepath = os.path.join(self.save_dir, filename)
        
        # 计算重投影误差
        object_points = [self.objp for _ in range(len(self.calibration_images))]
        total_error = 0
        for i in range(len(object_points)):
            projected_points, _ = cv2.projectPoints(
                object_points[i], [], [], self.camera_matrix, self.dist_coeffs)
            error = cv2.norm(self.calibration_points[i], projected_points, cv2.NORM_L2) / len(projected_points)
            total_error += error
        mean_error = total_error / len(object_points)
        
        # 准备保存数据
        calibration_data = {
            'calibration_time': timestamp,
            'pattern_size': list(self.pattern_size),
            'square_size': float(self.square_size),
            'num_images': len(self.calibration_images),
            'reprojection_error': float(mean_error),
            'camera_matrix': self.camera_matrix.tolist(),
            'distortion_coefficients': self.dist_coeffs.ravel().tolist(),
            'image_size': [int(self.current_image.shape[1]), int(self.current_image.shape[0])]
        }
        
        try:
            with open(filepath, 'w') as f:
                yaml.dump(calibration_data, f, default_flow_style=False)
            
            rospy.loginfo(f"标定结果已保存到: {filepath}")
            return True
            
        except Exception as e:
            rospy.logerr(f"保存标定结果失败: {e}")
            return False
    
    def display_image(self):
        """显示图像和GUI"""
        if self.current_image is None:
            return
            
        # 选择显示的图像
        if self.show_undistorted and self.calibrated:
            display_img = cv2.undistort(self.current_image, self.camera_matrix, self.dist_coeffs)
        else:
            display_img = self.current_image.copy()
        
        # 绘制棋盘格角点
        if self.chessboard_detected and self.current_corners is not None:
            cv2.drawChessboardCorners(display_img, self.pattern_size, self.current_corners, True)
        
        # 添加状态信息
        self.draw_status_info(display_img)
        
        # 显示图像
        cv2.imshow('Camera Calibration', display_img)
        
        # 处理键盘输入
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # 空格键捕获图像
            self.capture_calibration_image()
        elif key == ord('c') or key == ord('C'):  # C键执行标定
            self.calibrate_camera()
        elif key == ord('a') or key == ord('A'):  # A键切换显示模式
            if self.calibrated:
                self.show_undistorted = not self.show_undistorted
                mode = "去畸变" if self.show_undistorted else "原图"
                rospy.loginfo(f"切换显示模式: {mode}")
            else:
                rospy.logwarn("请先完成标定")
        elif key == ord('s') or key == ord('S'):  # S键保存结果
            self.save_calibration_results()
        elif key == ord('q') or key == ord('Q') or key == 27:  # Q键或ESC退出
            rospy.signal_shutdown("用户退出")
    
    def draw_status_info(self, img):
        """绘制状态信息"""
        # 设置文本参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        line_height = 25
        
        # 背景矩形
        overlay = img.copy()
        cv2.rectangle(overlay, (10, 10), (400, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
        
        y_pos = 35
        
        # 操作说明
        cv2.putText(img, "Controls:", (15, y_pos), font, font_scale, (255, 255, 255), thickness)
        y_pos += line_height
        cv2.putText(img, "SPACE: Capture  C: Calibrate", (15, y_pos), font, 0.5, (200, 200, 200), 1)
        y_pos += 20
        cv2.putText(img, "A: Toggle view  S: Save  Q: Quit", (15, y_pos), font, 0.5, (200, 200, 200), 1)
        y_pos += 25
        
        # 状态信息
        # 棋盘格检测状态
        status_color = (0, 255, 0) if self.chessboard_detected else (0, 0, 255)
        status_text = "DETECTED" if self.chessboard_detected else "NOT FOUND"
        cv2.putText(img, f"Chessboard: {status_text}", (15, y_pos), font, font_scale, status_color, thickness)
        y_pos += line_height
        
        # 已捕获图像数量
        cv2.putText(img, f"Captured images: {len(self.calibration_images)}", (15, y_pos), font, font_scale, (255, 255, 255), thickness)
        y_pos += line_height
        
        # 标定状态
        if self.calibrated:
            # 计算当前重投影误差
            if len(self.calibration_images) > 0:
                object_points = [self.objp for _ in range(len(self.calibration_images))]
                total_error = 0
                for i in range(len(object_points)):
                    projected_points, _ = cv2.projectPoints(
                        object_points[i], [], [], self.camera_matrix, self.dist_coeffs)
                    error = cv2.norm(self.calibration_points[i], projected_points, cv2.NORM_L2) / len(projected_points)
                    total_error += error
                mean_error = total_error / len(object_points)
                cv2.putText(img, f"Calibrated: Error {mean_error:.3f}px", (15, y_pos), font, font_scale, (0, 255, 0), thickness)
            else:
                cv2.putText(img, "Calibrated: YES", (15, y_pos), font, font_scale, (0, 255, 0), thickness)
        else:
            cv2.putText(img, "Calibrated: NO", (15, y_pos), font, font_scale, (255, 255, 255), thickness)
        y_pos += line_height
        
        # 显示模式
        if self.calibrated:
            view_mode = "UNDISTORTED" if self.show_undistorted else "ORIGINAL"
            cv2.putText(img, f"View: {view_mode}", (15, y_pos), font, font_scale, (255, 255, 0), thickness)
        
        # 显示相机信息（如果可用）
        if self.camera_info is not None:
            info_text = f"Camera: {self.camera_info.width}x{self.camera_info.height}"
            cv2.putText(img, info_text, (15, img.shape[0] - 20), font, 0.5, (200, 200, 200), 1)
    
    def print_camera_info(self):
        """打印相机信息"""
        if self.camera_info is None:
            return
            
        info_dict = {
            "header": {
                "seq": self.camera_info.header.seq,
                "stamp": {
                    "secs": self.camera_info.header.stamp.secs,
                    "nsecs": self.camera_info.header.stamp.nsecs
                },
                "frame_id": self.camera_info.header.frame_id
            },
            "height": self.camera_info.height,
            "width": self.camera_info.width,
            "distortion_model": self.camera_info.distortion_model,
            "D": list(self.camera_info.D),
            "K": list(self.camera_info.K),
            "R": list(self.camera_info.R),
            "P": list(self.camera_info.P),
            "binning_x": self.camera_info.binning_x,
            "binning_y": self.camera_info.binning_y,
            "roi": {
                "x_offset": self.camera_info.roi.x_offset,
                "y_offset": self.camera_info.roi.y_offset,
                "height": self.camera_info.roi.height,
                "width": self.camera_info.roi.width,
                "do_rectify": self.camera_info.roi.do_rectify
            }
        }
        
        rospy.loginfo("相机信息:")
        rospy.loginfo(json.dumps(info_dict, indent=2))
    
    def run(self):
        """运行节点"""
        # 等待第一帧图像
        rospy.loginfo("等待相机数据...")
        while not rospy.is_shutdown() and (self.current_image is None or self.camera_info is None):
            rospy.sleep(0.1)
        
        if not rospy.is_shutdown():
            rospy.loginfo("相机数据接收正常")
            self.print_camera_info()
        
        # 主循环
        try:
            rospy.spin()
        except KeyboardInterrupt:
            rospy.loginfo("程序被用户中断")
        finally:
            cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        node = IntrinsicCalibrationNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr(f"节点运行错误: {e}")
    finally:
        cv2.destroyAllWindows()