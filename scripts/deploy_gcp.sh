# Runs the search engine on GCP. Before this, run notebooks/build_index_gcp.ipynb.
# Run the commands one by one in Cloud Shell, from the main folder of the project.
# Based on run_frontend_in_gcp.sh from the staff.

PROJECT_NAME="YOUR_PROJECT_NAME_HERE"
GOOGLE_ACCOUNT_NAME="YOUR_ACCOUNT_NAME_HERE"   # without the @post.bgu.ac.il part
INSTANCE_NAME="search-engine"
REGION=us-central1
ZONE=us-central1-c
IP_NAME="search-engine-ip"

gcloud config set project $PROJECT_NAME
gcloud config set compute/zone $ZONE

# 1. Public IP, and a firewall rule that opens port 8080
gcloud compute addresses create $IP_NAME --region=$REGION
INSTANCE_IP=$(gcloud compute addresses describe $IP_NAME --region=$REGION --format="get(address)")
gcloud compute firewall-rules create allow-search-8080 \
  --allow tcp:8080 --source-ranges 0.0.0.0/0 --target-tags search-engine

# 2. Create the machine: 4 CPUs, 16 GB memory
gcloud compute instances create $INSTANCE_NAME \
  --machine-type=e2-standard-4 \
  --image-family=debian-12 --image-project=debian-cloud \
  --boot-disk-size=50GB --boot-disk-type=pd-ssd \
  --address=$INSTANCE_IP --tags=search-engine \
  --scopes=https://www.googleapis.com/auth/cloud-platform

# 3. Copy the code to the machine and connect to it
gcloud compute scp --recurse src requirements.txt $GOOGLE_ACCOUNT_NAME@$INSTANCE_NAME:~
gcloud compute ssh $GOOGLE_ACCOUNT_NAME@$INSTANCE_NAME

################################################################################
# Steps 4-6 run inside the machine

# 4. Install the packages
sudo apt-get update
sudo apt-get install -y python3-venv tmux
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 5. Copy the index files from the bucket
BUCKET="gs://ir-assignment3-adroit-nimbus-516209"
mkdir index
gsutil -m cp -r $BUCKET/postings_gcp $BUCKET/title_index $BUCKET/anchor_index \
  $BUCKET/doc_info $BUCKET/pr $BUCKET/pageviews.parquet index/

# 6. Run the server. Run "tmux" first, so the server continues after we disconnect.
#    To leave tmux: Ctrl+B and then D. To return: tmux attach
#    The loop starts the server again if it crashes.
while true; do python src/search_frontend.py; sleep 3; done

################################################################################
# 7. Check from outside the machine
curl "http://$INSTANCE_IP:8080/search?query=hello"

# 8. After the testing period: delete everything, to stop the charges
gcloud compute instances delete $INSTANCE_NAME
gcloud compute firewall-rules delete allow-search-8080
gcloud compute addresses delete $IP_NAME --region=$REGION
