#!/bin/sh
# Copies of the backups in object storage (S3), away from the disk that holds the data and its backups; run with
# rclone by the offsite-backup service in docker-compose.yml. The bucket is the "offsite" remote, which rclone reads
# from the RCLONE_CONFIG_OFFSITE_* settings there: on this computer the MinIO in compose (a stand-in), on a server a
# bucket at another provider or in another region (infra/README.md, "Backups").
#
#   sh /offsite.sh every              copy every new backup now and every OFFSITE_EVERY_MINUTES (what the service runs)
#   sh /offsite.sh list               the copies in the bucket, newest first
#   sh /offsite.sh fetch KIND NAME    make sure the backup NAME (KIND: redis or qdrant) is in /restore, the local
#                                     backups' volume mounted writable: if it is not, copy it back from the bucket
#                                     (python infra/ops.py restore-redis / restore-qdrant run this first)
#
# `rclone copy` adds what the bucket does not have yet and never deletes there: a backup deleted on this computer (by
# the local retention, by mistake, with its whole volume) keeps its copy. The bucket has its own retention, per kind:
# the OFFSITE_KEEP_REDIS / OFFSITE_KEEP_QDRANT newest copies stay, and so does the copy of every backup still on this
# computer; older ones are deleted. A count, not an age, so if the backups stop, the last good copies are never deleted
# for being old. A copy whose backup is still here is never deleted, or the next round would upload it again (an old
# snapshot kept here with an older index version, for example: 480 MB every round). A failed round is logged and
# tried again at the next time.
set -u
bucket="offsite:$OFFSITE_BUCKET"

# KIND, rclone's filter for its finished backups (a Redis backup is written as .part first; a Qdrant snapshot is
# moved into its collection's folder once whole), how many copies of it the bucket keeps
copy_and_trim() {
    rclone copy "/backups/$1" "$bucket/$1" --include "$2" || return 1
    # time|path of every copy of this kind, newest first; delete all but the KEEP newest and those still here
    rclone lsf --recursive --files-only --format tp --separator '|' "$bucket/$1" | sort -r |
        tail -n "+$(($3 + 1))" | cut -d'|' -f2 | while read -r old; do
            [ -e "/backups/$1/$old" ] && continue
            rclone deletefile "$bucket/$1/$old" && echo "offsite copy: deleted $1/$old (more than $3)"
        done
}

# NAME VALUE: one gauge for this job to Prometheus' Pushgateway (PUSHGATEWAY_URL), as redis-backup.sh does: an
# alert fires when its last successful round is too long ago (infra/prometheus/alerts.yml, BackupMissing).
report() {
    wget -q -O /dev/null --post-data "# TYPE $1 gauge
$1 $2
" "$PUSHGATEWAY_URL/metrics/job/offsite-backup" || echo "could not report $1 to the Pushgateway" >&2
}

case "${1:-}" in
every)
    report backup_every_seconds "$((OFFSITE_EVERY_MINUTES * 60))"
    report backup_started_timestamp_seconds "$(date +%s)"
    while :; do
        if copy_and_trim redis 'redis-*.rdb' "$OFFSITE_KEEP_REDIS" &&
           copy_and_trim qdrant '*/*.snapshot' "$OFFSITE_KEEP_QDRANT"; then
            echo "offsite copy: $(rclone lsf --recursive --files-only "$bucket" | wc -l) backups in $OFFSITE_BUCKET"
            report backup_last_success_timestamp_seconds "$(date +%s)"
            report backup_every_seconds "$((OFFSITE_EVERY_MINUTES * 60))" # again: a Pushgateway that missed the first
        else
            echo "offsite copy failed; next try in $OFFSITE_EVERY_MINUTES minutes" >&2
        fi
        sleep "$((OFFSITE_EVERY_MINUTES * 60))"
    done
    ;;
list)
    rclone lsf --recursive --files-only --format tsp --separator '  ' "$bucket" | sort -r
    ;;
fetch)
    kind=$2 name=$3
    for here in "/restore/$name" /restore/*/"$name"; do # redis: NAME; qdrant: <collection>/NAME
        [ -f "$here" ] && exit 0 # on this computer: nothing to fetch
    done
    path=$(rclone lsf --recursive --files-only "$bucket/$kind" |
           awk -v n="$name" '$0 == n || substr($0, length($0) - length(n)) == "/" n { print; exit }')
    [ -n "$path" ] || { echo "no backup named $name, neither here nor in $OFFSITE_BUCKET" >&2; exit 1; }
    echo "$name is not in the local backups: copying it back from $OFFSITE_BUCKET"
    rclone copyto "$bucket/$kind/$path" "/restore/$path"
    ;;
*)
    echo "usage: sh /offsite.sh every | list | fetch redis|qdrant NAME" >&2
    exit 2
    ;;
esac
