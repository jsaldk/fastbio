from setuptools import Extension, setup

setup(ext_modules=[Extension("nextlib._fasta", ["src/nextlib/_fasta.c"], optional=True)])
