from setuptools import setup, find_packages

setup(
    name="isl-classifier",
    version="1.0.0",
    description="Indian Sign Language real-time classifier (Hybrid CNN+Transformer)",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "opencv-python>=4.8.0",
        "Pillow>=10.0.0",
        "numpy>=1.24.0",
    ],
)
