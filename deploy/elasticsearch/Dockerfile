# Elasticsearch for a host that mounts the data volume owned by root.
# Elasticsearch refuses to run as root, so the entrypoint fixes the volume's
# ownership and then drops to the elasticsearch user.
FROM docker.elastic.co/elasticsearch/elasticsearch:8.15.3
USER root
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
