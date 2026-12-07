#!/bin/sh

check_sudo() {
    if sudo -V 2>/dev/null ; then
        export SUDO=sudo
    else
        export SUDO=
    fi
}

activate_python_venv() {
    if [ "${MILVUS_USE_PYTHON_VENV}" != "ON" ] ; then
        return 0
    fi

    if [ -n "${VIRTUAL_ENV}" ] ; then
        return 0
    fi

    python3 -m venv "${HOME}/.venv" || exit 1
    . "${HOME}/.venv/bin/activate" || exit 1
}

install_linux_cmake_clang_toolchain() {
    echo 'Pip install clang toolchain.'
    if [ -n "${VIRTUAL_ENV}" ] ; then
        pip3 install -U pip scikit-build wheel
        pip3 install cmake clang-tidy~=17.0 clang-format~=17.0
    else
        pip3 install --user -U pip scikit-build wheel
        pip3 install --user cmake clang-tidy~=17.0 clang-format~=17.0
    fi
}

ensure_conan_default_profile() {
    # Conan needs a default profile to resolve/build dependencies.
    # Create it if it doesn't exist (common on fresh machines/CI).
    if ! command -v conan >/dev/null 2>&1 ; then
        echo 'ERROR: conan is not available; cannot detect default profile.'
        exit 1
    fi

    # Check if default profile already exists
    if conan profile path default >/dev/null 2>&1; then
        echo 'Conan default profile exists.'
        return 0
    fi

    echo 'Detecting Conan default profile...'
    conan profile detect --force || exit 1

    if ! conan profile path default >/dev/null 2>&1; then
        echo 'ERROR: Conan default profile was not created.'
        exit 1
    fi
}

install_conan() {
    # Milvus SDK C++ supports a Conan-managed dependency workflow.
    # Make sure Conan is available for build scripts (scripts/build.sh).
    if [ -x "$(command -v conan)" ] ; then
        echo "Conan already installed: $(conan --version 2>/dev/null)"
        ensure_conan_default_profile
        return 0
    fi

    echo 'Installing Conan (v2) via pip...'

    # Ensure pip3 exists (package managers already install python3-pip above on Linux).
    if ! command -v pip3 >/dev/null 2>&1 ; then
        echo 'ERROR: pip3 is not available; cannot install Conan.'
        echo 'Please install python3-pip first.'
        exit 1
    fi

    # Inside a virtualenv, pip --user is invalid; install into the venv.
    # Otherwise use --user to avoid requiring sudo/polluting system Python.
    if [ -n "${VIRTUAL_ENV}" ] ; then
        pip3 install -U "conan==2.33.0" || exit 1
    else
        pip3 install --user -U "conan==2.33.0" || exit 1
    fi

    if ! command -v conan >/dev/null 2>&1 ; then
        echo 'ERROR: Conan was installed but is not on PATH.'
        echo 'Try opening a new shell or add your user base bin dir to PATH (often ~/.local/bin).'
        exit 1
    fi

    echo "Conan installed: $(conan --version 2>/dev/null)"
    ensure_conan_default_profile
}

# Starting from macOS 14(Sonoma), Apple implemented stricter security measures,
# that prevent standard package managers like pip from modifying system-owned directories, even with sudo.
# We have to use python virtual environments to install the packages.
# Note that "pip3 install --user" doesn't work for virtual environments.
install_mac_cmake_clang_toolchain() {
    echo 'Pip install clang toolchain.'
    pip3 install -U pip scikit-build wheel
    pip3 install cmake clang-tidy~=17.0 clang-format~=17.0
}

install_deps_for_ubuntu_common() {
    check_sudo

    ${SUDO} apt-get update

    # patch for install tzdata under noninteractive
    if [ -z "${SUDO}" ] ; then
        DEBIAN_FRONTEND=noninteractive DEBCONF_NONINTERACTIVE_SEEN=true apt-get -y install tzdata
    else
        ${SUDO} DEBIAN_FRONTEND=noninteractive DEBCONF_NONINTERACTIVE_SEEN=true apt-get -y install tzdata
    fi

    ${SUDO} apt-get -y install gpg wget gcc g++ ccache make \
                       libssl-dev iwyu lcov git python3-pip python3-venv clang-format clang-tidy
    activate_python_venv
    install_linux_cmake_clang_toolchain
    install_conan

    echo 'Pip install docker for integration tests.'
    if [ -n "${VIRTUAL_ENV}" ] ; then
        pip3 install "docker>=7.0.0"
    else
        pip3 install --user "docker>=7.0.0"
    fi
}

install_deps_for_ubuntu() {
    install_deps_for_ubuntu_common
}

install_deps_for_fedora_common() {
    check_sudo
    ${SUDO} dnf -y install gcc gcc-c++ python2 gpg wget ccache make openssl-devel which lcov git rpm-build cpio python3-pip perl perl-core
    activate_python_venv
    install_linux_cmake_clang_toolchain
    install_conan

    echo 'Pip install docker for integration tests.'
    if [ -n "${VIRTUAL_ENV}" ] ; then
        pip3 install "docker>=7.0.0"
    else
        pip3 install --user "docker>=7.0.0"
    fi
}

install_deps_for_centos_8() {
    check_sudo
    ${SUDO} dnf -y install epel-release
    ${SUDO} dnf -y install gcc gcc-c++ python2 gpg wget ccache make openssl-devel which lcov git rpm-build python3-pip
    install_linux_cmake_clang_toolchain
    install_conan
}

install_deps_for_centos_7() {
    check_sudo
    ${SUDO} yum -y install epel-release centos-release-scl
    ${SUDO} yum -y install gcc gcc-c++ python gpg wget ccache make openssl-devel which lcov git rpm-build python3-pip
    ${SUDO} yum -y install devtoolset-7

    scl enable devtoolset-7 bash
    install_linux_cmake_clang_toolchain
    install_conan
}

install_deps_for_macos() {
    if [ -x "$(command -v brew)" ] ; then
        brew install wget lcov llvm openssl@3 ccache
    else
        echo 'Detect using macos but brew seems not installed.'
        exit 1
    fi
    install_mac_cmake_clang_toolchain
    install_conan
}

if uname | grep -wq Linux ; then
    if [ -x "$(command -v apt)" ]; then
        # for ubuntu
        if grep -q 'Ubuntu 18.04' /etc/issue ; then
            install_deps_for_ubuntu
        elif grep -q 'Ubuntu 20.04' /etc/issue ; then
            install_deps_for_ubuntu
        elif grep -q 'Ubuntu 22.04' /etc/issue ; then
            install_deps_for_ubuntu
        elif grep -q 'Ubuntu 24.04' /etc/issue ; then
            install_deps_for_ubuntu
        fi
    elif [ -x "$(command -v yum)" ] ; then
        # for os support yum
        if grep -q 'CentOS Linux release 7' /etc/redhat-release ; then
            install_deps_for_centos_7
        elif grep -q 'Red Hat Enterprise Linux release 7' /etc/redhat-release ; then
            install_deps_for_centos_7
        elif grep -q 'CentOS Linux release 8' /etc/redhat-release ; then
            install_deps_for_centos_8
        elif grep -q 'CentOS Stream release 8' /etc/redhat-release ; then
            install_deps_for_centos_8
        elif grep -q 'Red Hat Enterprise Linux release 8' /etc/redhat-release ; then
            install_deps_for_centos_8
        elif grep -q 'Fedora release' /etc/redhat-release ; then
            install_deps_for_fedora_common
        fi
    fi
elif uname | grep -wq Darwin ; then
    install_deps_for_macos
fi

