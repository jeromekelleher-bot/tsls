(sec_quickstart)=

# Quickstart

Create a {class}`tsls.Hmm` from a tskit tree sequence. Supply one allele
index per site in the query haplotype, using {data}`tsls.MISSING_DATA`
for missing observations. {meth}`tsls.Hmm.viterbi` returns the copying
path as segments in right-to-left order.
