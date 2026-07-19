cd /Users/zaeemasghar/Documents/AppRocket/hackthon

docker run --rm \
  -v "$(pwd)/genome_firewall_data_ecoli/fasta:/data/fasta:ro" \
  -v "$(pwd)/genome_firewall_data_ecoli/amrfinder_out:/data/out" \
  ncbi/amr \
  amrfinder -n /data/fasta/562.96944.fna -O Escherichia --plus \
  -o /data/out/562.96944_amrfinder.tsv --threads 2

head genome_firewall_data_ecoli/amrfinder_out/562.96944_amrfinder.tsv