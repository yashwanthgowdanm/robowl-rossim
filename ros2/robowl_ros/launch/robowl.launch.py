from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    arm = LaunchConfiguration("arm")
    return LaunchDescription([
        DeclareLaunchArgument("arm", default_value="right", description="bowling arm: left or right"),
        Node(package="robowl_ros", executable="eye", name="eye"),
        Node(package="robowl_ros", executable="bowler", name="bowler", parameters=[{"arm": arm}], output="screen"),
    ])
