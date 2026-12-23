from setuptools import setup
setup(name="robowl_ros", version="2.0.0", packages=["robowl_ros"],
      data_files=[("share/ament_index/resource_index/packages", ["resource/robowl_ros"]),
                  ("share/robowl_ros", ["package.xml"]), ("share/robowl_ros/launch", ["launch/robowl.launch.py"])],
      install_requires=["setuptools"], zip_safe=True,
      entry_points={"console_scripts": ["bowler = robowl_ros.bowler:main", "eye = robowl_ros.eye:main"]})
