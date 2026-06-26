FROM postgres:17

ENV POSTGRES_USER=user
ENV POSTGRES_PASSWORD=1234
ENV POSTGRES_DB=articles

EXPOSE 5432

COPY schema.sql /docker-entrypoint-initdb.d/01-schema.sql
