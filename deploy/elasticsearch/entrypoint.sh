#!/bin/bash
set -e
chown -R 1000:0 /usr/share/elasticsearch/data
exec chroot --userspec=1000:0 / /bin/tini -- /usr/local/bin/docker-entrypoint.sh eswrapper
