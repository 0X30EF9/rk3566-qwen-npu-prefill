ARG BASE_IMAGE=ros:humble-ros-base
FROM ${BASE_IMAGE}

ARG USER_ID=1000
ARG GROUP_ID=1000
ARG USERNAME=rosuser

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=humble \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    curl \
    g++-aarch64-linux-gnu \
    git \
    python3 \
    python3-pip \
    ros-humble-rmw-cyclonedds-cpp \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# Idempotently create non-root user matching host UID/GID.
RUN set -eux; \
    existing_user="$(getent passwd "${USER_ID}" | cut -d: -f1 || true)"; \
    if [ -n "${existing_user}" ] && [ "${existing_user}" != "${USERNAME}" ]; then \
      userdel -r "${existing_user}" 2>/dev/null || userdel "${existing_user}"; \
    fi; \
    existing_group="$(getent group "${GROUP_ID}" | cut -d: -f1 || true)"; \
    if [ -n "${existing_group}" ] && [ "${existing_group}" != "${USERNAME}" ]; then \
      groupdel "${existing_group}" 2>/dev/null || true; \
    fi; \
    if ! getent group "${USERNAME}" >/dev/null 2>&1; then \
      groupadd --gid "${GROUP_ID}" "${USERNAME}"; \
    fi; \
    if ! id -u "${USERNAME}" >/dev/null 2>&1; then \
      useradd --uid "${USER_ID}" --gid "${GROUP_ID}" -m -s /bin/bash "${USERNAME}"; \
    fi; \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > "/etc/sudoers.d/${USERNAME}"; \
    chmod 0440 "/etc/sudoers.d/${USERNAME}"; \
    mkdir -p /workspaces/rk3566-qwen-npu-prefill && chown -R "${USER_ID}:${GROUP_ID}" /workspaces

WORKDIR /workspaces/rk3566-qwen-npu-prefill

COPY docker/entrypoint.sh /ros_entrypoint_custom.sh
RUN sed -i 's/\r$//' /ros_entrypoint_custom.sh && chmod +x /ros_entrypoint_custom.sh

USER ${USERNAME}
ENTRYPOINT ["/ros_entrypoint_custom.sh"]
CMD ["/bin/bash"]
