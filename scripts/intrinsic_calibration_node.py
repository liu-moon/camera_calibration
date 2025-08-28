#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError

class IntrinsicCalibrationNode:
    def __init__(self):
        rospy.init_node('intrinsic_calibration_node', anonymous=True)
            # 测试导入
        try:
            import cv2
            import numpy as np
            rospy.loginfo(f"OpenCV version: {cv2.__version__}")
            rospy.loginfo(f"NumPy version: {np.__version__}")
            rospy.loginfo("cv2 and numpy imported successfully!")
        except ImportError as e:
            rospy.logerr(f"Import error: {e}")
            return
        self.bridge = CvBridge()
        
        # 在这里添加你的初始化代码
        
    def run(self):
        rospy.spin()

if __name__ == '__main__':
    try:
        node = IntrinsicCalibrationNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
