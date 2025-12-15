from setuptools import setup, find_packages

setup(
    name='cb18',
    version='1.0',
    packages=find_packages(),
    install_requires=[
        'torch',
        'numpy',
        'pandas',
        'pyyaml',
        'bayesian-optimization',
        'scikit-learn'
    ],
)