FROM archlinux:latest

RUN pacman -Syu --noconfirm \
    base-devel \
    git \
    less \
    sudo \
    curl \
    wget \
    bash \
    tar \
    unzip \
    openssh \
    procps-ng \
    ca-certificates \
    texlive-basic \
    texlive-binextra \
    texlive-latex \
    texlive-latexrecommended \
    texlive-latexextra \
    texlive-fontsrecommended \
    texlive-publishers \
    texlive-mathscience \
    texlive-pictures \
    texlive-bibtexextra \
    poppler \
    && pacman -Scc --noconfirm

RUN useradd -m -s /bin/bash codespace \
    && echo "codespace ALL=(ALL) NOPASSWD:ALL" \
    > /etc/sudoers.d/codespace \
    && chmod 0440 /etc/sudoers.d/codespace

USER codespace
