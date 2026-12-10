from glob import glob
from setuptools import setup

package_name = "foundation_model_perception"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Open-vocabulary RGB-D perception node (DINOv2 + CLIP fusion, Grounding DINO + SAM 2).",
    license="Apache-2.0",
    entry_points={"console_scripts": ["perception_node = foundation_model_perception.perception_node:main"]},
)
