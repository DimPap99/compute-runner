# A throwaway OpenSSH server for the real-SSH tests (tests/real_ssh.py, D-14). The tests publish it
# on 127.0.0.1 only and remove it afterwards. python:3.12-slim has ensurepip, so the runs' virtual
# environments really build.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install --yes --no-install-recommends openssh-server \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/sh runner \
    && install --directory --mode=700 --owner=runner --group=runner /home/runner/.ssh \
    && mkdir --parents /run/sshd \
    && ssh-keygen -A

EXPOSE 22

# The login key comes with each container (AUTHORIZED_KEY), so one image serves every session.
# Keys only, no root, TCP forwarding for the jump host; in the foreground, logging to stderr.
CMD echo "$AUTHORIZED_KEY" > /home/runner/.ssh/authorized_keys \
    && chown runner:runner /home/runner/.ssh/authorized_keys \
    && chmod 600 /home/runner/.ssh/authorized_keys \
    && exec /usr/sbin/sshd -D -e -o PasswordAuthentication=no -o PermitRootLogin=no -o AllowTcpForwarding=yes
