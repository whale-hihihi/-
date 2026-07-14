from setuptools import find_packages, setup

package_name = 'go2_follow'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/follow_params.yaml']),
        ('share/' + package_name + '/launch', ['launch/follow_pipeline.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Sentry Dev Team',
    maintainer_email='dev@sentry.ai',
    description='Active following FSM + MPC orchestration for Go2 (Phase 3)',
    license='MIT',
    entry_points={
        'console_scripts': [
            'follow_node = go2_follow.follow_node:main',
        ],
    },
)
