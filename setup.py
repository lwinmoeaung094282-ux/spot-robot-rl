"""Installation script for the spot_robot package."""

from setuptools import find_packages, setup

setup(
    name="spot_robot",
    version="0.1.0",
    author="Spot Robot Project",
    description="Isaac Lab locomotion tasks for Boston Dynamics Spot.",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[],
    entry_points={},
)
