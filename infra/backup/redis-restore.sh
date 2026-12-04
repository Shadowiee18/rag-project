#!/bin/sh
# Put a Redis backup (redis-backup.sh) back in place. `python infra/ops.py restore-redis <file>` runs this in a one-off
# container of the redis service, with the redis service itself and everything that writes to it stopped:
#   sh /restore.sh <file>      (/backups: the backups, read-only; /data: Redis's own volume)
# What /data held before is moved aside to /data/before-restore-<time>, not deleted, so a restore can be undone; if
# this script fails, it is moved back.
set -eu
backup="/backups/$1"
[ -f "$backup" ] || { echo "no backup named $1" >&2; exit 1; }

aside="/data/before-restore-$(date -u +%Y%m%d-%H%M%S)"
mkdir "$aside"
undo() {
    if [ "$done" != yes ]; then
        echo "restore failed: putting back what was there" >&2
        rm -rf /data/appendonlydir /data/dump.rdb
        mv "$aside"/* /data/ 2>/dev/null || true
    fi
}
done=no
trap undo EXIT
for file in /data/appendonlydir /data/dump.rdb; do
    if [ -e "$file" ]; then mv "$file" "$aside/"; fi
done
cp "$backup" /data/dump.rdb

# With the append-only file on (docker-compose.yml), Redis loads only that file when it starts and ignores dump.rdb
# (an empty Redis, if there is none). So: start Redis once with it off, which loads dump.rdb, then switch it on:
# Redis then writes a new append-only file from what it holds (Redis's documented way from RDB to AOF). The next
# normal start loads that, with the restored data. Only this container can reach this Redis (127.0.0.1).
printf 'requirepass %s\n' "$REDIS_PASSWORD" > /run/redis/redis.conf
redis-server /run/redis/redis.conf --appendonly no --bind 127.0.0.1 --dir /data &
server=$!
until redis-cli ping 2>/dev/null | grep -q PONG; do # it answers LOADING until the file is read
    kill -0 "$server" 2>/dev/null || { echo "Redis could not load $1" >&2; exit 1; } # it stopped: a broken file
    sleep 0.2
done
redis-cli config set appendonly yes >/dev/null
persistence() { redis-cli info persistence | tr -d '\r'; }
until persistence | grep -q '^aof_rewrite_in_progress:0$' && persistence | grep -q '^aof_rewrite_scheduled:0$' &&
      [ -f /data/appendonlydir/appendonly.aof.manifest ]; do
    sleep 0.2
done
persistence | grep -q '^aof_last_bgrewrite_status:ok$'
echo "restored $1: $(redis-cli dbsize) keys; what was there before is in $aside"
redis-cli shutdown >/dev/null || true # it closes the connection as it stops
wait
done=yes
