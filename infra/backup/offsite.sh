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
# the local retention, by mistake, with its whole volume) keeps its copy. The bucket has its own retention: the
# OFFSITE_KEEP newest copies of each kind stay, older ones are deleted. A count, not an age, so if the backups stop,
# the last good copies are never deleted for being old. A failed round is logged and tried again at the next time.
set -u
bucket="offsite:$OFFSITE_BUCKET"

# KIND, rclone's filter for its finished backups (a Redis backup is written as .part first; a Qdrant snapshot is
# moved into its collection's folder once whole)
copy_and_trim() {
    rclone copy "/backups/$1" "$bucket/$1" --include "$2" || return 1
    # time|path of every copy of this kind, newest first; delete all but the OFFSITE_KEEP newest
    rclone lsf --recursive --files-only --format tp --separator '|' "$bucket/$1" | sort -r |
        tail -n "+$((OFFSITE_KEEP + 1))" | cut -d'|' -f2 | while read -r old; do
            rclone deletefile "$bucket/$1/$old" && echo "offsite copy: deleted $1/$old (more than $OFFSITE_KEEP)"
        done
}

case "${1:-}" in
every)
    while :; do
        if copy_and_trim redis 'redis-*.rdb' && copy_and_trim qdrant '*/*.snapshot'; then
            echo "offsite copy: $(rclone lsf --recursive --files-only "$bucket" | wc -l) backups in $OFFSITE_BUCKET"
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
