from setuptools import find_packages, setup

package_name = 'go2_eskf'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/eskf_params.yaml']),
        ('share/' + package_name + '/launch', ['launch/eskf.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Sentry Dev Team',
    maintainer_email='dev@sentry.ai',
    description='ESKF multi-source 3D target tracking node for Go2 sentry system (Phase 3)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'eskf_node = go2_eskf.eskf_node:main',
        ],
    },
)
