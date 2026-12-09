# cSpell:disable

FROM archlinux:latest

# System utilities and LaTeX toolchain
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
    icu \
    openssl \
    krb5 \
    libunwind \
    zlib \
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

# PowerShell
ARG PS_VERSION=7.7.1
ARG PS_SHA256=a65a8c81e51dbc4d4f492c737b0a0c635444107748bfb470b04819932dde79eb

RUN curl -fL --retry 3 \
    -o /tmp/powershell.tar.gz \
    "https://github.com/PowerShell/PowerShell/releases/download/v${PS_VERSION}/powershell-${PS_VERSION}-linux-x64.tar.gz" \
    && echo "${PS_SHA256}  /tmp/powershell.tar.gz" | sha256sum -c - \
    && mkdir -p "/opt/microsoft/powershell/${PS_VERSION}" \
    && tar -xzf /tmp/powershell.tar.gz \
       -C "/opt/microsoft/powershell/${PS_VERSION}" \
    && chmod +x "/opt/microsoft/powershell/${PS_VERSION}/pwsh" \
    && ln -sfn "/opt/microsoft/powershell/${PS_VERSION}/pwsh" \
       /usr/local/bin/pwsh \
    && rm /tmp/powershell.tar.gz \
    && pwsh --version

# Non-root development user
RUN useradd -m -s /bin/bash codespace \
    && echo "codespace ALL=(ALL) NOPASSWD:ALL" \
       > /etc/sudoers.d/codespace \
    && chmod 0440 /etc/sudoers.d/codespace

USER codespace