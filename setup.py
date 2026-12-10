from setuptools import find_packages, setup

setup(
    name="open-vocabulary-3d-robot-perception",
    version="0.1.0",
    description="Open-vocabulary 3D scene understanding and traversability for autonomous robots",
    packages=find_packages(include=["models*", "perception*", "geometry*", "mapping*", "simulation*"]),
    package_data={"simulation": ["raycast.c"]},
    python_requires=">=3.10",
    install_requires=["torch>=2.1", "numpy", "scipy", "opencv-python", "pyyaml", "scikit-learn"],
)
