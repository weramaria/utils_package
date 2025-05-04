from setuptools import setup, find_packages

setup(
    name='utils_package',
    version='0.1.0',
    packages= find_packages(), #['my_utils'],
    install_requires=[
        "pandas>=2.1.2",
        "numpy>=1.26.1",
        "scipy>=1.11.3",
        "toml==0.10.2",
        "tomli==2.0.1",
        "tomlkit==0.12.3",
        "json5==0.9.14",
        "jsonpointer==2.4",
        "jsonschema==4.19.1",
        "jsonschema-specifications==2023.7.1",
        "orjson==3.10.7",
        'PyYAML==6.0.1',
        "typing_extensions==4.12.2",
        "threadpoolctl==3.2.0",
        "pycountry==24.6.1",
    ],
    author='Wera Eckhoff',
    author_email='weraeckhoff@gmail.com',
    description='A collection of utility functions',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url = 'https://gitlab.kws.de/rd-sbce-bta/qgbs/connected-seeds/utils_package.git',  # Update with your repo URL
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.6',
)
