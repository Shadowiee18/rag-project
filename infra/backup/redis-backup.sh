#!/bin/sh
# Backups of Redis (the invite codes, profiles and limits), run by the redis-backup service in docker-compose.yml.
# The invite codes exist only there (as hashes; the codes themselves are printed once): without a backup, a lost
# volume or a FLUSHALL locks every student out until new codes are handed out.
#
# A backup now, then one every BACKUP_EVERY_HOURS: `redis-cli --rdb` asks Redis for a snapshot of everything at one
# moment (Redis's own RDB file, made by a fork of the server, so Redis keeps answering) and saves it here as
# redis-<UTC time>.rdb. It is written under a temporary name first, so a file with the final name is always whole.
# The BACKUP_KEEP newest stay; older ones are deleted. Restore: `python infra/ops.py restore-redis <file>`.
# A failed backup is logged and tried again soon: after 5 minutes, then 10, 20, ... never longer than the interval
# (as src/ragapp/backup.py), so a Redis still starting after a restart of the computer does not cost the day's
# backup; the service keeps running. It also tells Prometheus'
# Pushgateway (PUSHGATEWAY_URL) when it started, how often it runs and when its last backup succeeded; an alert
# fires when that is too long ago (infra/prometheus/alerts.yml, BackupMissing), so a failing job is not only logged.
set -u
cd /data # this service's own volume (redis_backups)

# NAME VALUE: one gauge for this job, POSTed (replaces only that metric; the text format ends each line with a
# newline). A Pushgateway that does not answer is logged; the backups go on.
report() {
    wget -q -O /dev/null --post-data "# TYPE $1 gauge
$1 $2
" "$PUSHGATEWAY_URL/metrics/job/redis-backup" || echo "could not report $1 to the Pushgateway" >&2
}
interval=$((BACKUP_EVERY_HOURS * 3600))
report backup_every_seconds "$interval"
report backup_started_timestamp_seconds "$(date +%s)"

retry=300 # seconds before the next try after a failure; doubles, at most the interval
while :; do
    name="redis-$(date -u +%Y%m%d-%H%M%S).rdb"
    if redis-cli -h redis --rdb "$name.part" >/dev/null && mv "$name.part" "$name"; then
        echo "redis backup: $name ($(wc -c <"$name") bytes)"
        report backup_last_success_timestamp_seconds "$(date +%s)"
        report backup_every_seconds "$interval" # again: a Pushgateway that missed the first
        ls -1 redis-*.rdb | sort -r | tail -n "+$((BACKUP_KEEP + 1))" | xargs -r rm -f --
        wait=$interval retry=300
    else
        wait=$retry retry=$((retry * 2))
        [ "$wait" -gt "$interval" ] && wait=$interval
        [ "$retry" -gt "$interval" ] && retry=$interval
        echo "redis backup failed; next try in $((wait / 60)) minutes" >&2
        rm -f -- *.part
    fi
    sleep "$wait"
done
