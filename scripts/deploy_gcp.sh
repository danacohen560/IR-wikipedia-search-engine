#!/bin/bash
# Builds the index and runs the server on one Compute Engine machine.
# Run the parts one at a time from Cloud Shell, from the repository root.
# Based on the staff's run_frontend_in_gcp.sh.
#
#   bash scripts/deploy_gcp.sh create | setup | build | serve | check | small | bucket | delete
set -euo pipefail

PROJECT="YOUR_PROJECT_ID"
DATA_BUCKET="gs://BUCKET_FROM_ASSIGNMENT_3"   # where the preprocessed parquet files are
INDEX_BUCKET="gs://YOUR_INDEX_BUCKET"         # your public bucket, linked in the report
ZONE=us-central1-c
REGION=us-central1
VM=search-engine
IP_NAME=search-engine-ip

run() { gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --command "$1"; }
ip() { gcloud compute addresses describe "$IP_NAME" --project "$PROJECT" --region "$REGION" --format='get(address)'; }

case "${1:-}" in
create)   # fixed IP, open port 8080, 4 CPUs / 16 GB machine
  gcloud compute addresses create "$IP_NAME" --project "$PROJECT" --region "$REGION"
  gcloud compute firewall-rules create allow-search-8080 --project "$PROJECT" \
    --allow tcp:8080 --source-ranges 0.0.0.0/0 --target-tags search-engine
  gcloud compute instances create "$VM" --project "$PROJECT" --zone "$ZONE" \
    --machine-type e2-standard-4 --image-family debian-12 --image-project debian-cloud \
    --boot-disk-size 150GB --boot-disk-type pd-balanced \
    --address "$(ip)" --tags search-engine \
    --scopes https://www.googleapis.com/auth/cloud-platform
  ;;
setup)    # copy the code and install packages
  run "mkdir -p ~/app"
  gcloud compute scp --recurse src requirements.txt "$VM":~/app --project "$PROJECT" --zone "$ZONE"
  run "sudo apt-get update -q && sudo apt-get install -yq python3-venv tmux &&
       python3 -m venv ~/venv && ~/venv/bin/pip install -q -r ~/app/requirements.txt"
  ;;
build)    # runs inside tmux, so it survives a closed connection
  run "tmux new-session -d -s build 'set -e; mkdir -p ~/parquet; cd ~/app; {
         gsutil -u $PROJECT -m cp -n \"$DATA_BUCKET/*.parquet\" ~/parquet/
         ~/venv/bin/python -m src.indexing.build_index --input ~/parquet --output ~/index --workers 4 --stem
         curl -fL -o ~/pageviews.bz2 https://dumps.wikimedia.org/other/pageview_complete/monthly/2021/2021-08/pageviews-202108-user.bz2
         ~/venv/bin/python -m src.indexing.build_pageviews ~/pageviews.bz2 ~/index
       } 2>&1 | tee ~/build.log'"
  echo "Follow with: gcloud compute ssh $VM --project $PROJECT --zone $ZONE --command 'tail -f build.log'"
  ;;
serve)    # a system service: restarts after a crash or a reboot
  run "printf '%s\n' '[Unit]' 'After=network-online.target' '[Service]' \
         \"User=\$USER\" \"WorkingDirectory=\$HOME/app\" \"Environment=INDEX_DIR=\$HOME/index\" \
         \"ExecStart=\$HOME/venv/bin/python -m src.search_frontend\" 'Restart=always' 'RestartSec=3' \
         '[Install]' 'WantedBy=multi-user.target' | sudo tee /etc/systemd/system/search.service >/dev/null &&
       sudo systemctl daemon-reload && sudo systemctl enable search && sudo systemctl restart search"
  ;;
check)    # query the public address, the way the staff will
  curl -s -w '\n%{time_total} seconds\n' "http://$(ip):8080/search?query=Silk+Road+trade" | tail -c 400
  ;;
small)    # cheaper machine once the index is built (2 CPUs / 8 GB)
  gcloud compute instances stop "$VM" --project "$PROJECT" --zone "$ZONE"
  gcloud compute instances set-machine-type "$VM" --machine-type e2-standard-2 --project "$PROJECT" --zone "$ZONE"
  gcloud compute instances start "$VM" --project "$PROJECT" --zone "$ZONE"
  ;;
bucket)   # copy the index to your bucket and print the listing for the report
  run "gsutil -m rsync -r ~/index $INDEX_BUCKET/index"
  gsutil du -ch "$INDEX_BUCKET"
  ;;
delete)   # after the testing period: stops all charges for the machine and the IP
  gcloud compute instances delete "$VM" --project "$PROJECT" --zone "$ZONE"
  gcloud compute firewall-rules delete allow-search-8080 --project "$PROJECT"
  gcloud compute addresses delete "$IP_NAME" --project "$PROJECT" --region "$REGION"
  ;;
*) grep '^#' "$0"; exit 1 ;;
esac
