# FR3_PC
FROM althack/ros2:jazzy-cuda-dev

# Build arg passed from devcontainer.json
ARG WORKSPACE=/ros2_ws
ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=jazzy
# ENV PIP_BREAK_SYSTEM_PACKAGES=1

RUN apt-get update \
   && apt-get -y install --no-install-recommends\
    build-essential \
    cmake \
    git \
    wget \
    libeigen3-dev \
    libpoco-dev \
    libfmt-dev \
    pybind11-dev \
    python3.12-venv

RUN python3 -m venv --system-site-packages /venv
ENV PATH="/venv/bin:$PATH"

# ENV VERSION=0.19.0

# RUN wget https://github.com/frankarobotics/libfranka/releases/download/${VERSION}/libfranka_${VERSION}_jammy_amd64.deb
# RUN wget https://github.com/frankarobotics/libfranka/releases/download/${VERSION}/libfranka_${VERSION}_jammy_amd64.deb.sha256
# RUN sha256sum -c libfranka_${VERSION}_jammy_amd64.deb.sha256
# RUN sudo dpkg -i libfranka_${VERSION}_jammy_amd64.deb

# Install required ROS packages (C+P from Adam's docker, with ros version freeze)
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
   && apt-get -y install --no-install-recommends\
   python3-tk \
   ros-jazzy-rviz2 \
   ros-jazzy-control-toolbox \
   ros-jazzy-cv-bridge \
   ros-jazzy-rclpy \
   ros-jazzy-rcl-interfaces \
   ros-jazzy-sensor-msgs \
   ros-jazzy-geometry-msgs \
   ros-jazzy-visualization-msgs \
   ros-jazzy-tf2-ros \
   ros-jazzy-message-filters \
   ros-jazzy-rosidl-default-generators \
   ros-jazzy-rosidl-default-runtime \
#  ros-jazzy-moveit-py \  doesn't exist
   ros-jazzy-moveit-configs-utils \
   ros-jazzy-moveit-planners \
   ros-jazzy-moveit-setup-assistant \
   ros-jazzy-moveit-servo \
   ros-jazzy-moveit-simple-controller-manager \
   ros-jazzy-moveit-resources-panda-moveit-config \
   ros-jazzy-ros2-control \
   ros-jazzy-joint-state-broadcaster \
   ros-jazzy-joint-state-publisher \
   ros-jazzy-joint-trajectory-controller \
   ros-jazzy-realsense2-camera \
   ros-jazzy-pinocchio \
   #
   # Clean up
   && apt-get autoremove -y \
   && apt-get clean -y \
   && rm -rf /var/lib/apt/lists/*
ENV DEBIAN_FRONTEND=dialog



# Install required python modules (C+P from Adam's docker)
# RUN pip install numpy==1.26.4 
# RUN pip install numpy
# RUN pip install opencv-python 
RUN python3 -m pip install pyassimp \
   scipy \
   transitions \
   setuptools \
   pymodbus \
   ipykernel \
   icecream \
   typing_extensions\
   FreeSimpleGUI \
   roboticstoolbox-python 
   # catkin_pkg
   
#    #torch torchvision timm scikit-learn


# Set up auto-source of workspace for ros user
ARG WORKSPACE
RUN echo "if [ -f ${WORKSPACE}/install/setup.bash ]; then source ${WORKSPACE}/install/setup.bash; fi" >> /home/ros/.bashrc

################
# uncomment below for nvidia support
# Expose the nvidia driver to allow opengl 
# Dependencies for glvnd and X11.
################
RUN apt-get update \
 && apt-get install -y -qq --no-install-recommends \
  libglvnd0 \
  libgl1 \
  libglx0 \
  libegl1 \
  libxext6 \
  libx11-6 \
   && apt-get autoremove -y \
   && apt-get clean -y \
   && rm -rf /var/lib/apt/lists/*

# Env vars for the nvidia-container-runtime.
ENV NVIDIA_VISIBLE_DEVICES all
ENV NVIDIA_DRIVER_CAPABILITIES graphics,utility,compute

ENV QT_X11_NO_MITSHM=1

# installing missing dependancies
RUN apt-get update \
   && apt-get -y install --no-install-recommends\
   ros-jazzy-ros-testing \
   ros-jazzy-example-interfaces \
   ros-jazzy-moveit-resources-fanuc-moveit-config \
   ros-jazzy-moveit-resources-fanuc-description \
   ros-jazzy-teleop-twist-joy \
   ros-jazzy-teleop-twist-keyboard \
   ros-jazzy-realsense2-description \
   ros-jazzy-sick-safetyscanners2 \
   ros-jazzy-ros-gz \
   ros-jazzy-sdformat-urdf \
   ros-jazzy-gz-ros2-control \
   ros-jazzy-moveit-resources-pr2-description \
   ros-jazzy-demo-nodes-cpp \
   # ros-jazzy-warehouse-ros-mongo \
   freeglut3-dev \
   ros-jazzy-hardware-interface-testing \
   libqt5opengl5-dev \
   ros-jazzy-position-controllers \
   python3-coverage\ 
   ros-jazzy-launch-pytest\ 
   ros-jazzy-rmf-utils\ 
   ros-jazzy-warehouse-ros-sqlite\ 
   ros-jazzy-test-msgs\ 
   ros-jazzy-ackermann-steering-controller\ 
   ros-jazzy-diff-drive-controller\ 
   ros-jazzy-force-torque-sensor-broadcaster\ 
   ros-jazzy-imu-sensor-broadcaster\ 
   ros-jazzy-mecanum-drive-controller\ 
   ros-jazzy-tricycle-controller\ 
   ros-jazzy-octomap \
   ros-jazzy-moveit-resources \
   python3-requests \
   ros-jazzy-robotiq-description \
   ros-jazzy-robotiq-controllers \
   ros-jazzy-zed-description \
   ros-jazzy-parallel-gripper-controller \
   ros-jazzy-ros2-controllers \
   #
   # Clean up
   && apt-get autoremove -y \
   && apt-get clean -y \
   && rm -rf /var/lib/apt/lists/*

RUN apt-get update \
   && apt-get -y install --no-install-recommends\
   libgtest-dev \
   libgmock-dev \
   ros-jazzy-py-binding-tools\
   ros-jazzy-rviz-visual-tools\
   ros-jazzy-graph-msgs\
   #
   # Clean up
   && apt-get autoremove -y \
   && apt-get clean -y \
   && rm -rf /var/lib/apt/lists/*

# reinstall packages needed to run Adam's old code
RUN pip install numpy==1.26.4 
RUN pip install scipy==1.11.4

# Safran vision Python dependencies (installed into /venv via PATH).
COPY vision_stack/requirements-ros.txt /tmp/requirements-ros.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements-ros.txt



# rosdep init only - do NOT rosdep update here
# rosdep update is handled in postCreateCommand so it always uses
# a fresh index rather than one baked into the image at build time
RUN rosdep init || true

WORKDIR ${WORKSPACE}

COPY .devcontainer/entrypoint.sh /entrypoint.sh
# COPY .devcontainer/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]