# Single image containing the full stack: ROS 2 Jazzy + the Python vision
# pipeline (framework-free core in src/ and the ROS adapter in ros2/).
#
# This is the image the VS Code dev container builds. To run the pipeline
# inside another (e.g. the FR3) devcontainer instead, see docs/install-ros.md.
#
# Build:  docker build -t vision-ros2 .            (context = vision_stack/)
# Run:    docker run --rm -it vision-ros2          -> vision-stack CLI menu
#         docker run --rm -it vision-ros2 bash     -> ROS-sourced shell
#         docker run --rm -it vision-ros2 ros2 launch safran_vision_ros2 vision_node.launch.py

FROM ros:jazzy-ros-base

WORKDIR /app

ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=jazzy

# System packages: build toolchain for the message package, the ROS runtime
# dependencies of the adapter node, and the native libraries OpenCV/Open3D need.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    build-essential \
    cmake \
    python3-pip \
    python3-dev \
    python-is-python3 \
    python3-colcon-common-extensions \
    libgl1 \
    mesa-vulkan-drivers \
    libglib2.0-0 \
    libusb-1.0-0 \
    libusb-1.0-0-dev \
    usbutils \
    udev \
    ros-jazzy-rosidl-default-generators \
    ros-jazzy-cv-bridge \
    ros-jazzy-message-filters \
    ros-jazzy-tf2-ros \
    ros-jazzy-librealsense2 \
    ros-jazzy-realsense2-camera \
    ros-jazzy-realsense2-camera-msgs \
    ros-jazzy-realsense2-description \
    ros-jazzy-visualization-msgs \
    ros-jazzy-rviz2 \
    && rm -rf /var/lib/apt/lists/*

# Add corporate root certificates to the container trust store so pip can reach
# PyPI through the corporate MITM proxy.
# Copies the folder (not *.crt) so the build still works when no certs are present.
COPY certs/ /usr/local/share/ca-certificates/
RUN update-ca-certificates

# One Python for the whole image. Ubuntu 24.04 marks the system Python as
# externally managed (PEP 668); since the container is already an isolated
# environment, we install straight into it (no venv) so colcon-generated node
# launchers and `python -m vision_stack` share the SAME interpreter that also
# provides rclpy, cv_bridge's cv2, and numpy.
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Point pip, requests, and OpenSSL at the system CA bundle so they honour the
# corporate root certificates we just installed.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    PIP_DEFAULT_TIMEOUT=600 \
    PIP_RETRIES=10

# Only the pip delta on top of ROS (numpy + OpenCV come from the system /
# cv_bridge, so they are deliberately NOT listed here).
COPY requirements-ros.txt .
RUN python3 -m pip install --no-cache-dir --ignore-installed -r requirements-ros.txt

COPY . .

# Build the ROS 2 workspace (both packages) with symlinked installs so the
# bundled assets under /app/assets resolve at runtime via runtime_config.
RUN . "/opt/ros/${ROS_DISTRO}/setup.sh" \
    && cd /app/ros2 \
    && colcon build --symlink-install

# Ensure the entrypoint is executable (Windows checkouts may drop the exec bit).
RUN chmod +x /app/ros2/entrypoint.sh

# Source ROS + the built overlay in interactive shells for convenience.
RUN echo "source /opt/ros/${ROS_DISTRO}/setup.bash" >> /root/.bashrc \
    && echo "[ -f /app/ros2/install/setup.bash ] && source /app/ros2/install/setup.bash" >> /root/.bashrc

# entrypoint.sh sources ROS + the overlay, then execs the command.
ENTRYPOINT ["/app/ros2/entrypoint.sh"]

# Default: the interactive vision-stack CLI. Override with `bash` or a
# `ros2 launch ...` command as shown in the header.
CMD ["python", "-m", "vision_stack"]
