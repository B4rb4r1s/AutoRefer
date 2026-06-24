#!/bin/bash
# Инициализация БД вручную (если не через docker-entrypoint-initdb.d)
psql -U user -d articles -f /tmp/schema.sql
