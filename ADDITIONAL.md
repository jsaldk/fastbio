# Additional FastBio tools

> **All credit belongs to the original authors 🙏**
> `fastbio` is provided purely for **convenience and runtime speed**. Every algorithm, model architecture, trained checkpoint, database, and scientific breakthrough accelerated here was created by the amazing original authors and research groups credited below — **thank you** for building and sharing these open-science tools with the community! Please cite the original papers and follow each upstream project's license whenever you use these tools.

**AI-accelerated native Rust, C, and CUDA rewrites of widely used bioinformatics and protein ML tools** — inspired by [**colabfold-cuda**](https://github.com/sokrypton/colabfold-cuda) by [Sergey Ovchinnikov](https://github.com/sokrypton), which sparked this effort by showing how far standalone, zero-bloat native ports can push scientific bioinformatics software.

[Main catalog](README.md) · [Benchmarks](#benchmarks) · [Installation](README.md#install-a-single-tool) · [All upstream notices](NOTICE.md)

## Original Tools, Authors, and Papers

| Original Tool | Original Authors | Links & License |
| :--- | :--- | :--- |
| [**JET2**](http://www.lcqb.upmc.fr/JET2/) (2015) | Elodie Laine, Alessandra Carbone (JET2); Stefan Engelen, Ladislas A. Trojan, Sophie Sacquin-Mora, Richard Lavery & Alessandra Carbone (JET) | [Code](http://www.lcqb.upmc.fr/JET2/) · [JET2](https://doi.org/10.1371/journal.pcbi.1004580) · [JET](https://doi.org/10.1371/journal.pcbi.1000267) · Clean-room from papers (upstream: academic Java dist) · [fastbio](tools/jet2-fast/README.md) |
| [**GrASP**](https://github.com/tiwarylab/GrASP) | Zachary Smith, Pratyush Tiwary et al. (Tiwary Research Group, UMD) | [Code](https://github.com/tiwarylab/GrASP) · [Paper](https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698) · MIT · [fastbio](tools/grasp-fast/README.md) |
| [**MSMS**](https://ccsb.scripps.edu/msms/) (v2.6.1, rolling-probe SES/SAS molecular surface triangulation) | Michel F. Sanner, Arthur J. Olson & Jean-Claude Spehner (Scripps) | [Code](https://ccsb.scripps.edu/msms/) · [Paper](https://doi.org/10.1002/(SICI)1097-0282(199603)38:3%3C305::AID-BIP4%3E3.0.CO;2-Y) · Academic / Clean-room MIT · [fastbio](tools/msms-fast/README.md) |
| [**trimAl**](https://github.com/inab/trimal) (v1.4.rev15) | Salvador Capella-Gutierrez, Jose M. Silla-Martinez & Toni Gabaldón | [Code](https://github.com/inab/trimal) · [Paper](https://doi.org/10.1093/bioinformatics/btp348) · GPL-3.0 · [fastbio](tools/trimal-fast/README.md) |
| [**MCL**](https://micans.org/mcl/) (14-137, Markov Cluster Algorithm) | Stijn van Dongen (EBI) | [Code](https://micans.org/mcl/) · [Paper](https://doi.org/10.1137/040608635) · GPL-3.0 · [fastbio](tools/mcl-fast/README.md) |
| [**Newick Utilities**](https://github.com/tjunier/newick_utils) (1.6, 12 `nw_*` phylogenetic tree tools) | Thomas Junier & Evgeny M. Zdobnov (Univ. of Geneva / SIB) | [Code](https://github.com/tjunier/newick_utils) · [Paper](https://doi.org/10.1093/bioinformatics/btq243) · BSD-3-Clause · [fastbio](tools/newick-utils-fast/README.md) |
| [**PHYLIP**](https://phylipweb.github.io/phylip/) (3.697, `neighbor`/`dnadist`/`protdist`/`seqboot`/`consense`) | Joseph Felsenstein (Univ. of Washington) | [Code](https://phylipweb.github.io/phylip/) · [Paper](https://doi.org/10.1111/j.1096-0031.1989.tb00562.x) · BSD-2-Clause / BSD-3-Clause · [fastbio](tools/phylip-fast/README.md) |
| [**FastME**](https://gite.lirmm.fr/atgc/FastME) (2.1.5, BioNJ/NJ/UNJ/TaxAdd, BalME/OLSME NNI & SPR, DNA/Protein distances & bootstrap) | Vincent Lefort, Richard Desper & Olivier Gascuel (LIRMM / CNRS) | [Code](https://gite.lirmm.fr/atgc/FastME) · [Paper](https://doi.org/10.1093/molbev/msv150) · GPL-3.0 · [fastbio](tools/fastme-fast/README.md) |
| [**IQ-TREE**](https://github.com/iqtree/iqtree2) (1.6.2, ML phylogenetics, `MFP`, `SH-aLRT`, `UFBoot`) | Bui Quang Minh, Heiko A. Schmidt, Olga Chernomor, Dominik Schrempf, Michael D. Woodhams, Arndt von Haeseler & Robert Lanfear | [Code](https://github.com/iqtree/iqtree2) · [Paper](https://doi.org/10.1093/molbev/msaa015) · GPL-2.0 · [fastbio](tools/iqtree-fast/README.md) |
| [**RAxML**](https://github.com/stamatak/standard-RAxML) (8.2.12, ML phylogenetics & rapid bootstrap) | Alexandros Stamatakis | [Code](https://github.com/stamatak/standard-RAxML) · [Paper](https://doi.org/10.1093/bioinformatics/btu033) · GPL-3.0 / Clean-room MIT · [fastbio](tools/raxml-fast/README.md) |
| [**DIALIGN-T**](https://dialign-tx.gobics.de/) (v0.2.2, segment-based multiple sequence alignment) | Amarendran R. Subramanian, Michael Kaufmann & Burkhard Morgenstern | [Code](https://dialign-tx.gobics.de/) · [Paper](https://doi.org/10.1186/1748-7188-3-6) · LGPL-2.1 / Clean-room MIT · [fastbio](tools/dialignt-fast/README.md) |
| [**Cutadapt**](https://github.com/marcelm/cutadapt) (3.1) | Marcel Martin (NBIS / SciLifeLab) | [Code](https://github.com/marcelm/cutadapt) · [Paper](https://doi.org/10.14806/ej.17.1.200) · MIT · [fastbio](tools/cutadapt-fast/README.md) |
| [**Trimmomatic**](https://github.com/usadellab/Trimmomatic) | Anthony M. Bolger, Marc Lohse, and Bjoern Usadel | [Code](https://github.com/usadellab/Trimmomatic) · [Paper](https://doi.org/10.1093/bioinformatics/btu170) · [GPL-3.0](https://github.com/usadellab/Trimmomatic/blob/main/LICENSE) · [fastbio](tools/trimmomatic-fast/README.md) |
| [**FastQC**](https://github.com/s-andrews/FastQC) | Simon Andrews | [Code](https://github.com/s-andrews/FastQC) · [GPL-3.0](https://github.com/s-andrews/FastQC/blob/master/LICENSE.txt) · [fastbio](tools/fastqc-fast/README.md) |
| [**BBTools BBMerge**](https://sourceforge.net/projects/bbmap/) (38.94) | Brian Bushnell, Jonathan Rood & Esther Singer (DOE JGI, LBNL) | [Code](https://sourceforge.net/projects/bbmap/) · [Paper](https://doi.org/10.1371/journal.pone.0185056) · BSD-3-Clause · [fastbio](tools/bbmerge-fast/README.md) |
| [**PEAR**](https://cme.h-its.org/exelixis/web/software/pear/) (v0.9.2, paired-end read merger) | Jiajie Zhang, Kassian Kobert, Tomáš Flouri & Alexandros Stamatakis (HITS) | [Code](https://cme.h-its.org/exelixis/web/software/pear/) · [Paper](https://doi.org/10.1093/bioinformatics/btt593) · CC BY-NC-SA / Clean-room MIT · [fastbio](tools/pear-fast/README.md) |
| [**MUMmer**](https://github.com/mummer4/mummer) (3.22 / NUCmer 3.07, `mummer`/`nucmer`/`delta-filter`/`show-coords`/`show-snps`) | Stefan Kurtz, Adam Phillippy, Arthur L. Delcher, Michael Smoot, Martin Shumway, Corina Antonescu & Steven L. Salzberg | [Code](https://github.com/mummer4/mummer) · [Paper](https://doi.org/10.1186/gb-2004-5-2-r12) · Artistic / MIT clean-room · [fastbio](tools/mummer-fast/README.md) |
| [**VSEARCH**](https://github.com/torognes/vsearch) (2.21.1, derep, sort, FASTQ filter/merge/stats, `search_exact`, `usearch_global`, `cluster_*`) | Torbjørn Rognes, Tomás Flouri, Ben Nichols, Christopher Quince & Frédéric Mahé | [Code](https://github.com/torognes/vsearch) · [Paper](https://doi.org/10.7717/peerj.2584) · GPL-3.0 · [fastbio](tools/vsearch-fast/README.md) |
| [**Jellyfish**](https://github.com/gmarcais/Jellyfish) (2.3.0, multi-threaded k-mer counter) | Guillaume Marçais & Carl Kingsford | [Code](https://github.com/gmarcais/Jellyfish) · [Paper](https://doi.org/10.1093/bioinformatics/btr011) · GPL-3.0 / Clean-room MIT · [fastbio](tools/jellyfish-fast/README.md) |
| [**KMC**](https://github.com/refresh-bio/KMC) (3.0.0, `kmc`/`kmc_dump`/`kmc_tools` k-mer counting & algebra) | Marek Kokot, Maciej Długosz & Sebastian Deorowicz (REFRESH) | [Code](https://github.com/refresh-bio/KMC) · [Paper](https://doi.org/10.1093/bioinformatics/btx304) · GPL-3.0 / Clean-room MIT · [fastbio](tools/kmc-fast/README.md) |
| [**Velvet**](https://github.com/dzerbino/velvet) (v1.2.10, `velveth` & `velvetg` de Bruijn graph assembler) | Daniel R. Zerbino & Ewan Birney (EMBL-EBI) | [Code](https://github.com/dzerbino/velvet) · [Paper](https://doi.org/10.1101/gr.074492.107) · GPL-2.0 / Clean-room MIT · [fastbio](tools/velvet-fast/README.md) |
| [**IDBA-UD**](https://github.com/loneknightpy/idba) (v1.1.1, `idba_ud` & `fq2fa` iterative metagenomic assembler) | Yu Peng, Henry C. M. Leung, S. M. Yiu & Francis Y. L. Chin (HKU) | [Code](https://github.com/loneknightpy/idba) · [Paper](https://doi.org/10.1093/bioinformatics/bts174) · GPL-2.0 / Clean-room MIT · [fastbio](tools/idba-fast/README.md) |
| [**SOAPdenovo2**](https://github.com/aquaskyline/SOAPdenovo2) (v2.04, `SOAPdenovo-63mer` genome assembler) | Ruibang Luo, Binghang Liu, Yinlong Xie, Zhenyu Li, Weihua Huang, Jianying Yuan et al. (BGI) | [Code](https://github.com/aquaskyline/SOAPdenovo2) · [Paper](https://doi.org/10.1186/2047-217X-1-18) · GPL-3.0 / Clean-room MIT · [fastbio](tools/soapdenovo2-fast/README.md) |
| [**minimap2**](https://github.com/lh3/minimap2) (2.17, `map-ont`/`map-pb`/`map-hifi`/`sr`/`asm5`/`asm10`/`asm20`) | Heng Li | [Code](https://github.com/lh3/minimap2) · [Paper](https://doi.org/10.1093/bioinformatics/bty191) · MIT · [fastbio](tools/minimap2-fast/README.md) |
| [**STAR**](https://github.com/alexdobin/STAR) (2.7.1a, spliced RNA-seq aligner) | Alexander Dobin, Carrie A. Davis, Felix Schlesinger, Jorg Drenkow, Chris Zaleski, Sonali Jha, Philippe Batut, Mark Chaisson & Thomas R. Gingeras | [Code](https://github.com/alexdobin/STAR) · [Paper](https://doi.org/10.1093/bioinformatics/bts635) · MIT · [fastbio](tools/star-fast/README.md) |
| [**Bowtie 1**](https://github.com/BenLangmead/bowtie) (v0.12.7, `bowtie`/`bowtie-build` ungapped short-read aligner) | Ben Langmead, Cole Trapnell, Mihai Pop & Steven L. Salzberg | [Code](https://github.com/BenLangmead/bowtie) · [Paper](https://doi.org/10.1186/gb-2009-10-3-r25) · Artistic / Clean-room MIT · [fastbio](tools/bowtie1-fast/README.md) |
| [**GMAP / GSNAP**](http://research-pub.gene.com/gmap/) (2019-09-12, spliced cDNA & RNA-seq aligner) | Thomas D. Wu & Colin K. Watanabe (Genentech) | [Code](http://research-pub.gene.com/gmap/) · [Paper](https://doi.org/10.1093/bioinformatics/bti310) · Clean-room MIT · [fastbio](tools/gmap-fast/README.md) |
| [**Cufflinks**](https://github.com/cole-trapnell-lab/cufflinks) (v2.2.1, transcript assembly & FPKM quantification) | Cole Trapnell, Brian A. Williams, Geo Pertea, Ali Mortazavi, Gordon Kwan, Marijke J. van Baren, Steven L. Salzberg, Barbara J. Wold & Lior Pachter | [Code](https://github.com/cole-trapnell-lab/cufflinks) · [Paper](https://doi.org/10.1038/nbt.1621) · Boost / Clean-room MIT · [fastbio](tools/cufflinks-fast/README.md) |
| [**ARAGORN**](http://www.ansikte.se/ARAGORN/) | Dean Laslett and Björn Canbäck | [Code](http://www.ansikte.se/ARAGORN/) · [Paper](https://doi.org/10.1093/nar/gkh152) · [Paper](https://doi.org/10.1093/bioinformatics/btm573) · [GPL-2.0](https://www.gnu.org/licenses/old-licenses/gpl-2.0.en.html) · [fastbio](tools/aragorn-fast/README.md) |
| [**Barrnap**](https://github.com/tseemann/barrnap) | Torsten Seemann | [Code](https://github.com/tseemann/barrnap) · [GPL-3.0](https://github.com/tseemann/barrnap/blob/master/LICENSE) · [fastbio](tools/barrnap-fast/README.md) |
| [**Glimmer**](https://ccb.jhu.edu/software/glimmer/) (3.02, `glimmer3`/`build-icm`/`long-orfs`/`extract`/`multi-extract`) | Arthur L. Delcher, Kirsten A. Bratke, Edwin C. Powers & Steven L. Salzberg (JHU) | [Code](https://ccb.jhu.edu/software/glimmer/) · [Paper](https://doi.org/10.1093/bioinformatics/btm009) · Artistic / MIT clean-room · [fastbio](tools/glimmer3-fast/README.md) |
| [**MEME Suite (`fimo`/`mast`)**](https://meme-suite.org/) (4.11.x) | Charles E. Grant, Timothy L. Bailey, William Stafford Noble & Michael Gribskov | [Code](https://meme-suite.org/) · [FIMO](https://doi.org/10.1093/bioinformatics/btr064) · [MAST](https://doi.org/10.1093/bioinformatics/14.1.48) · Clean-room MIT · [fastbio](tools/fimo-fast/README.md) |
| [**MinCED**](https://github.com/ctSkennerton/minced) (0.4.2, CRISPR array detection) | Connor T. Skennerton (MinCED); Charles Bland, Teresa L. Ramsey, Fareedah Sabree, Micheal Lowe, Kyndall Brown, Nikos C. Kyrpides & Philip Hugenholtz (CRT) | [Code](https://github.com/ctSkennerton/minced) · [Paper](https://doi.org/10.1186/1471-2105-8-209) · GPL-3.0 / Clean-room MIT · [fastbio](tools/minced-fast/README.md) |
| [**PILER-CR**](https://www.drive5.com/pilercr/) (v1.06, CRISPR repeat finder) | Robert C. Edgar | [Code](https://www.drive5.com/pilercr/) · [Paper](https://doi.org/10.1186/1471-2105-8-18) · Public Domain / Clean-room MIT · [fastbio](tools/pilercr-fast/README.md) |
| [**gffread / cuffcompare**](https://github.com/gpertea/gffread) (Cufflinks v2.2.1, GFF/GTF extraction & comparison) | Geo Pertea, Mihaela Pertea, Cole Trapnell et al. (JHU / Univ. of Washington) | [Code](https://github.com/gpertea/gffread) · [Paper](https://doi.org/10.12688/f1000research.23297.2) · MIT · [fastbio](tools/gffread-fast/README.md) |
| [**Picard**](https://github.com/broadinstitute/picard) (2.23.4, `MarkDuplicates`/`SortSam`/metrics) | Broad Institute | [Code](https://github.com/broadinstitute/picard) · MIT · [fastbio](tools/picard-fast/README.md) |
| [**BEDOPS**](https://github.com/bedops/bedops) (2.4.1, `bedops`/`sort-bed`/`bedmap`/`closest-features`/`bedextract`) | Shane Neph, M. Scott Kuehn, Alex P. Reynolds, Eric Haugen, Robert E. Thurman, Audra K. Johnson, Eric Rynes, Matthew T. Maurano, Jeff Vierstra, Sean Thomas, Richard Sandstrom, Eric Humbert & John A. Stamatoyannopoulos | [Code](https://github.com/bedops/bedops) · [Paper](https://doi.org/10.1093/bioinformatics/bts277) · GPL-2.0 · [fastbio](tools/bedops-fast/README.md) |
| [**BCFtools**](https://github.com/samtools/bcftools) (1.13, `view`/`stats`/`query`/`filter`/`sort`/`norm`/`concat`/`index`/`isec`/`reheader`) | Petr Danecek, James K. Bonfield, Jennifer Liddle, John Marshall, Valeriu Ohan, Martin O. Pollard, Andrew Whitwham, Thomas Keane, Shane A. McCarthy, Robert M. Davies & Heng Li | [Code](https://github.com/samtools/bcftools) · [Paper](https://doi.org/10.1093/gigascience/giab008) · MIT/Expat · [fastbio](tools/bcftools-fast/README.md) |
| [**CDBFASTA / CDBYANK**](https://github.com/gpertea/cdbfasta) (v0.99 / v0.981, FASTA/FASTQ random-access indexing) | Geo Pertea (JHU / TIGR) | [Code](https://github.com/gpertea/cdbfasta) · Artistic / Clean-room MIT · [fastbio](tools/cdbfasta-fast/README.md) |
| [**VarScan 2**](https://dkoboldt.github.io/varscan/) (v2.3.7, zero-JVM germline & somatic variant caller) | Daniel C. Koboldt, Qunyuan Zhang, David E. Larson, Dong Shen, Michael D. McLellan, Ling Lin, Christopher A. Miller, Elaine R. Mardis, Li Ding & Richard K. Wilson | [Code](https://dkoboldt.github.io/varscan/) · [Paper](https://doi.org/10.1101/gr.129684.111) · Clean-room MIT · [fastbio](tools/varscan-fast/README.md) |
| [**fastp**](https://github.com/OpenGene/fastp) | Shifu Chen, Yanqing Zhou, Yaru Chen, and Jia Gu | [Code](https://github.com/OpenGene/fastp) · [Paper](https://doi.org/10.1093/bioinformatics/bty560) · [MIT](https://github.com/OpenGene/fastp/blob/master/LICENSE) · [fastbio](tools/fastp-fast/README.md) |
| [**BBTools BBDuk**](https://sourceforge.net/projects/bbmap/) (38.94) | Brian Bushnell (DOE Joint Genome Institute, LBNL) | [Code](https://sourceforge.net/projects/bbmap/) · [Paper](https://doi.org/10.1371/journal.pone.0185056) · BSD-3-Clause · [fastbio](tools/bbduk-fast/README.md) |
| [**BWA-MEM**](https://github.com/lh3/bwa) (`bwa mem` / `bwa index` 0.7.17) | Heng Li | [Code](https://github.com/lh3/bwa) · [Paper](https://arxiv.org/abs/1303.3997) · GPL-3.0 · [fastbio](tools/bwamem-fast/README.md) |
| [**Bowtie 2**](https://github.com/BenLangmead/bowtie2) (`bowtie2` / `bowtie2-build` v2.4.2) | Ben Langmead & Steven L. Salzberg (Johns Hopkins) | [Code](https://github.com/BenLangmead/bowtie2) · [Paper](https://doi.org/10.1038/nmeth.1923) · GPL-3.0 · [fastbio](tools/bowtie2-fast/README.md) |
| [**SNAP**](https://github.com/amplab/snap) (v1.0beta.17, hash-table short-read aligner) | Matei Zaharia, William J. Bolosky, Kristal Curtis, Armando Fox, David Patterson et al. (UC Berkeley / Microsoft Research) | [Code](https://github.com/amplab/snap) · [Paper](https://arxiv.org/abs/1111.5572) · Apache-2.0 / Clean-room MIT · [fastbio](tools/snap-fast/README.md) |
| [**SAMtools**](https://github.com/samtools/samtools) | Heng Li, Bob Handsaker, Alec Wysoker, Tim Fennell, Jue Ruan, Nils Homer, Gabor Marth, Goncalo Abecasis, Richard Durbin, Petr Danecek, James K. Bonfield, Jennifer Liddle, John Marshall, Valeriu Ohan, Martin O. Pollard, Andrew Whitwham, Thomas Keane, Shane A. McCarthy, and Robert M. Davies | [Code](https://github.com/samtools/samtools) · [Paper](https://doi.org/10.1093/bioinformatics/btp352) · [Paper](https://doi.org/10.1093/gigascience/giab008) · [MIT](https://github.com/samtools/samtools/blob/develop/LICENSE) · [fastbio](tools/samtools-fast/README.md) |
| [**BamTools**](https://github.com/pezmaster31/bamtools) (v2.3.0, BAM stats/filter/convert/sort/coverage) | Derek W. Barnett, Erik K. Garrison, Aaron R. Quinlan, Michael P. Strömberg & Gabor T. Marth | [Code](https://github.com/pezmaster31/bamtools) · [Paper](https://doi.org/10.1093/bioinformatics/btr174) · MIT · [fastbio](tools/bamtools-fast/README.md) |
| [**ABySS**](https://github.com/bcgsc/abyss) (v1.5.2, `ABYSS` de Bruijn graph assembler) | Jared T. Simpson, Kim Wong, Shaun D. Jackman, Jacqueline E. Schein, Steven J. M. Jones & İnanç Birol (BCGSC) | [Code](https://github.com/bcgsc/abyss) · [Paper](https://doi.org/10.1101/gr.089532.108) · GPL-3.0 / Clean-room MIT · [fastbio](tools/abyss-fast/README.md) |
| [**Canu**](https://github.com/marbl/canu) (v1.4, long-read assembly pipeline) | Sergey Koren, Brian P. Walenz, Konstantin Berlin, Jason R. Miller, Nicholas H. Bergman & Adam M. Phillippy | [Code](https://github.com/marbl/canu) · [Paper](https://doi.org/10.1101/gr.215087.116) · GPL-2.0 / Apache-2.0 / Clean-room MIT · [fastbio](tools/canu-fast/README.md) |
| [**SGA**](https://github.com/jts/sga) (v0.10.13, string graph assembler) | Jared T. Simpson & Richard Durbin (Wellcome Sanger Institute) | [Code](https://github.com/jts/sga) · [Paper](https://doi.org/10.1101/gr.126953.111) · GPL-3.0 / Clean-room MIT · [fastbio](tools/sga-fast/README.md) |
| [**kallisto**](https://github.com/pachterlab/kallisto) | Nicolas L. Bray, Harold Pimentel, Páll Melsted, and Lior Pachter | [Code](https://github.com/pachterlab/kallisto) · [Paper](https://doi.org/10.1038/nbt.3519) · [BSD-2-Clause](https://github.com/pachterlab/kallisto/blob/master/license.txt) · [fastbio](tools/kallisto-fast/README.md) |
| [**Cuffdiff / Cuffquant / Cuffnorm**](https://github.com/cole-trapnell-lab/cufflinks) (v2.2.1, differential expression suite) | Cole Trapnell, David G. Hendrickson, Martin Sauvageau, Loyal Goff, John L. Rinn & Lior Pachter | [Code](https://github.com/cole-trapnell-lab/cufflinks) · [Paper](https://doi.org/10.1038/nbt.2450) · Boost / Clean-room MIT · [fastbio](tools/cuffdiff-fast/README.md) |

## Benchmarks

These tools remain available by name and in full builds. Use `fastbio list --all` for the full CLI registry or `bash install.sh --list-all` for every installable tool.

- [Protein interfaces and surfaces](#protein-interfaces-and-surfaces)
- [Alignments, clustering and trees](#alignments-clustering-and-trees)
- [Read quality and merging](#read-quality-and-merging)
- [Genome comparison and assembly](#genome-comparison-and-assembly)
- [Mapping and transcript assembly](#mapping-and-transcript-assembly)
- [Sequence features and annotation](#sequence-features-and-annotation)
- [Files, intervals and variants](#files-intervals-and-variants)
- [Read processing and mapping](#read-processing-and-mapping)
- [Assembly and RNA-seq](#assembly-and-rna-seq)

## Protein interfaces and surfaces

[JET2](tools/jet2-fast/README.md) · [GrASP](tools/grasp-fast/README.md) · [MSMS](tools/msms-fast/README.md)

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/jet2-fast/README.md">jet2-fast</a></b><br><sub>JET2 (2015) · <a href="http://www.lcqb.upmc.fr/JET2/">Code</a> · <a href="https://doi.org/10.1371/journal.pcbi.1004580">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2738-5166x.svg" alt="2738-5166x"><br><sub>vs Java JET2+MUSCLE v3 (8 thr) · v0.2.0: 1.96× 2k / 1.90× 10k (1t) · 1.86× (8t) vs v0.1.0</sub></td>
      <td><sub>124–155s → <b>0.03–0.05s</b></sub></td>
      <td><sub>858–963M → <b>8–11M</b> RAM</sub></td>
      <td><sub>GEMME Sp 0.995–0.998 (OXDA 0.958, DMS+)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/grasp-fast/README.md">grasp-fast</a></b><br><sub>GrASP <code>0a01251</code> · <a href="https://github.com/tiwarylab/GrASP">Code</a> · <a href="https://pubs.acs.org/doi/10.1021/acs.jcim.3c01698">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-140x-e2e.svg" alt="140x e2e"><br><sub>392× GNN</sub></td>
      <td><sub>88.1s → <b>0.63s</b> (5 PDB)</sub></td>
      <td><sub>n/r → <b>0.11G</b> VRAM (108M)</sub></td>
      <td><sub>r = 1.0000, 5/5</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-80-7x.svg" alt="80.7x"><br><sub>4 thr · 72.3× (1 thr) · v0.2.0: 1.72× (8t, −60% RSS) · 1.68× (16t, −72% RSS) vs v0.1.0</sub></td>
      <td><sub>88.1s → <b>1.09s</b> (4 thr)</sub></td>
      <td><sub>n/r → <b>&lt;256M</b> RAM (0 VRAM)</sub></td>
      <td><sub>r = 1.0000, 5/5</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/msms-fast/README.md">msms-fast</a></b><br><sub>MSMS v2.6.1 (v0.2.0) · <a href="https://ccsb.scripps.edu/msms/">Code</a> · <a href="https://doi.org/10.1002/(SICI)1097-0282(199603)38:3%3C305::AID-BIP4%3E3.0.CO;2-Y">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-8-8-9x.svg" alt="6.8-8.9x"><br><sub>8.9× <code>7ua3A</code> · +4.5× dense 3.5k 1t · +1.6× 32.7k <code>ases</code> (v0.2)</sub></td>
      <td><sub>5.98s → <b>0.67s</b> (<code>d=1.0</code>) · 7.86s → <b>1.16s</b> (<code>d=3.0</code>)</sub></td>
      <td><sub>157M RAM (0 VRAM; fixes <code>1tim</code> +4πR² bug)</sub></td>
      <td><sub>SAS 0.000% · SES +0.03% (<code>1crn</code>) · 0.023 Å dist</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-4-3-9x.svg" alt="3.4-3.9x"><br><sub>3.9× A5000 · 3.4× L40 (<code>7ua3A</code> 35.6k atoms, CUDA 13/12)</sub></td>
      <td><sub>5.98s → <b>1.54s</b> (A5000) · <b>1.74s</b> (L40)</sub></td>
      <td><sub><b>43–74M</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>24/24 CPU=L40=A5000 CU13=CU12 exact</sub></td>
    </tr>
  </tbody>
</table>

## Alignments, clustering and trees

[trimAl](tools/trimal-fast/README.md) · [MCL](tools/mcl-fast/README.md) · [Newick Utilities](tools/newick-utils-fast/README.md) · [PHYLIP](tools/phylip-fast/README.md) · [FastME](tools/fastme-fast/README.md) · [IQ-TREE](tools/iqtree-fast/README.md) · [RAxML](tools/raxml-fast/README.md) · [DIALIGN-T](tools/dialignt-fast/README.md)

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/trimal-fast/README.md">trimal-fast</a></b><br><sub>trimAl v1.4.rev15 (v0.2.0) · <a href="https://github.com/inab/trimal">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btp348">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-17-411x.svg" alt="17-411x"><br><sub>105–170× <code>-automated1</code> · +2.59× vs v0.1 (<code>colsim</code> 4.3×)</sub></td>
      <td><sub>16.1s → <b>0.11s</b> (hemo4188) · 6.52s → <b>0.038s</b> (long1000)</sub></td>
      <td><sub>138M → <b>67M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100% MD5 byte-identical (12 fmts, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/mcl-fast/README.md">mcl-fast</a></b><br><sub>MCL 14-137 (v0.2.0) · <a href="https://micans.org/mcl/">Code</a> · <a href="https://doi.org/10.1137/040608635">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-8-7-16-3x.svg" alt="8.7-16.3x"><br><sub>16.3× 100k/3M · +1.50× 5k 1t · +1.14× 50k 16t (v0.2)</sub></td>
      <td><sub>20.4s → <b>1.25s</b> (100k/3M) · 11.2s → <b>0.81s</b> (50k/1.5M)</sub></td>
      <td><sub>466M → <b>573M</b> RAM (0 VRAM)</sub></td>
      <td><sub>16/16 + 50k exact (ARI 1.000) · 100k ARI 0.99996</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/newick-utils-fast/README.md">newick-utils-fast</a></b><br><sub>Newick Utilities 1.6 (12 tools) · <a href="https://github.com/tjunier/newick_utils">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btq243">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-21-6-2156x.svg" alt="21.6-2156x"><br><sub>2,156× <code>nw_distance -mm</code> (1k; &gt;4,700× 2k) · 22–28× bootstrap (16t) · v0.2.0: 2.39× 2k <code>-mm</code> (1t, −52% RSS) · 1.92× 1k×2k <code>-mrn</code> vs v0.1.0</sub></td>
      <td><sub>75.1s → <b>0.035s</b> (1k <code>-mm</code>) · 5.19s → <b>0.195s</b> (1k×2k <code>reroot</code>)</sub></td>
      <td><sub>94M → <b>15M</b> (100k, −6.2×) · 39M → <b>4M</b> (<code>stats</code>, 0 VRAM)</sub></td>
      <td><sub>60/60 100% byte-exact <code>cmp</code> (1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/phylip-fast/README.md">phylip-fast</a></b><br><sub>PHYLIP 3.697 (5 tools, v0.2.0) · <a href="https://phylipweb.github.io/phylip/">Code</a> · <a href="https://doi.org/10.1111/j.1096-0031.1989.tb00562.x">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-13-2-1590x.svg" alt="13.2-1590x"><br><sub>1,590× <code>protdist</code> · +1.46× / −14.6× RSS <code>seqboot</code> (v0.2)</sub></td>
      <td><sub>421.5s → <b>0.265s</b> (<code>protdist</code>) · 46.8s → <b>0.072s</b> (<code>dnadist</code>)</sub></td>
      <td><sub>30M → <b>7M</b> (<code>dnadist</code>, −4.3×) · 4–158M (0 VRAM)</sub></td>
      <td><sub>67/67 verified (RF=0 · ≤2e-6 · 1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/fastme-fast/README.md">fastme-fast</a></b><br><sub>FastME 2.1.5 (v0.2.0) · <a href="https://gite.lirmm.fr/atgc/FastME">Code</a> · <a href="https://doi.org/10.1093/molbev/msv150">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-15-4-gt-652x.svg" alt="15.4-&gt;652x"><br><sub>&gt;652× DNA boot · +3.34× NNI · +1.76× 2k BioNJ (v0.2)</sub></td>
      <td><sub>&gt;360s → <b>0.55s</b> (100× boot) · 32.3s → <b>0.61s</b> (2k <code>BioNJ</code>)</sub></td>
      <td><sub>49M → <b>4.7M</b> (−10.4× prot) · 373M → <b>126M</b> (2k, 0 VRAM)</sub></td>
      <td><sub>RF=0 · 13/13 DNA 0.00e+00 · 1t=16t</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/iqtree-fast/README.md">iqtree-fast</a></b><br><sub>IQ-TREE 1.6.2 (v0.2.0) · <a href="https://github.com/iqtree/iqtree2">Code</a> · <a href="https://doi.org/10.1093/molbev/msaa015">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-5-23-2x.svg" alt="6.5-23.2x"><br><sub>23.2× vs 1t / 6.5× vs 16t · +1.26–2.08× vs v0.1</sub></td>
      <td><sub>198.4s → <b>8.55s</b> (1t) · 42.5s → <b>6.56s</b> (16t)</sub></td>
      <td><sub>54M → <b>50M</b> (0 VRAM)</sub></td>
      <td><sub>11/11 DNA+AA exact <code>lnL</code> · RF=0</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-13-7-112-8x.svg" alt="13.7-112.8x"><br><sub>112.8× vs 1t / 24.1× vs 16t A5000 (64×/13.7× L40) · 16.2× <code>200×5000 -te</code></sub></td>
      <td><sub>198.4s → <b>1.76s</b> (A5000 ML) · 21.7s → <b>1.34s</b> (L40)</sub></td>
      <td><sub>539M → <b>182M</b> + <b>0.23–0.70G</b> VRAM</sub></td>
      <td><sub>CU13=CU12=L40=A5000 (0.00e+00 ΔlnL)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/raxml-fast/README.md">raxml-fast</a></b><br><sub>RAxML 8.2.12 (v0.2.0) · <a href="https://github.com/stamatak/standard-RAxML">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btu033">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-14-8-27-1x.svg" alt="14.8-27.1x"><br><sub>25.5–27.1× <code>-f a</code> AA · 23.4× DNA · +1.20× DNA 16t (v0.2)</sub></td>
      <td><sub>242.0s → <b>9.50s</b> (AA <code>-f a</code>) · 86.4s → <b>5.84s</b> (<code>-f d</code>)</sub></td>
      <td><sub>Pure CPU (0 VRAM)</sub></td>
      <td><sub>8/8 <code>-f e</code> models |ΔlnL|≤0.0014 · RF=0 · r≥0.99995</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-39-6-64-0x.svg" alt="39.6-64.0x"><br><sub>64.0× H100 <code>-f a</code> AA N=100 · 39.6× H100 <code>-f d</code> AA (L40/A5000/A40/RTX 5090 verified)</sub></td>
      <td><sub>242.0s → <b>3.78s</b> (H100 <code>-f a</code>) · 86.4s → <b>2.18s</b> (<code>-f d</code>)</sub></td>
      <td><sub><b>0.28–1.54G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>12-way CPU=CU13=CU12 byte-exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/dialignt-fast/README.md">dialignt-fast</a></b><br><sub>DIALIGN-T v0.2.2 (segment-based protein &amp; DNA <code>-D</code> MSA) · <a href="https://dialign-tx.gobics.de/">Code</a> · <a href="https://doi.org/10.1186/1748-7188-3-6">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-71-7-107-5x.svg" alt="71.7-107.5x"><br><sub>107.5× <code>dna_50</code> · 86.9× <code>dna_100</code> · 79.8× <code>dhfr_50</code> · 71.7× <code>dhfr_200</code> (16t, default CPU) · v0.2.0: 1.50× prot S1 (1t–16t) · 1.51× prot_200 (8t) vs v0.1.0</sub></td>
      <td><sub>11.82s → <b>0.11s</b> (<code>dna_50</code>) · 51.98s → <b>0.73s</b> (<code>dhfr_200</code>)</sub></td>
      <td><sub>11M → <b>8M</b> RAM (0 VRAM)</sub></td>
      <td><sub>SP 0.97–1.02× (beats stock 7/9) · 96–98% F1</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-24-9-34-0x.svg" alt="24.9-34.0x"><br><sub>34.0× A5000 · 27.5× L40 (<code>dna_100</code>) · 24.9× A5000 (<code>dhfr_200</code>)</sub></td>
      <td><sub>33.28s → <b>0.98s</b> (A5000) · 51.98s → <b>2.09s</b> (<code>dhfr_200</code>)</sub></td>
      <td><sub><b>0.30–0.53G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>36/36 GPU=CPU 100% bit-exact</sub></td>
    </tr>
  </tbody>
</table>

## Read quality and merging

[Cutadapt](tools/cutadapt-fast/README.md) · [Trimmomatic](tools/trimmomatic-fast/README.md) · [FastQC](tools/fastqc-fast/README.md) · [BBMerge](tools/bbmerge-fast/README.md) · [PEAR](tools/pear-fast/README.md)

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/cutadapt-fast/README.md">cutadapt-fast</a></b><br><sub>Cutadapt 3.1 · <a href="https://github.com/marcelm/cutadapt">Code</a> · <a href="https://doi.org/10.14806/ej.17.1.200">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-7-0-90-2x.svg" alt="7.0-90.2x"><br><sub>10.3× PE 16t · 7.49× SE 1t · 1.50× PE <code>.gz</code> · v0.3.0: 4.09× IUPAC-N 1t / 3.90× 8t · 1.11× PE <code>.gz</code> (−20–25% RSS) vs v0.2.0</sub></td>
      <td><sub>1.50s → <b>0.119s</b> (PE 16t) · 4.40s → <b>2.05s</b> (PE <code>.gz</code>)</sub></td>
      <td><sub>78M → <b>44M</b> (−44% &lt;57M stk, 0 VRAM)</sub></td>
      <td><sub>100% exact MD5 · N-wildcard + <code>--info-file</code></sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/trimmomatic-fast/README.md">trimmomatic-fast</a></b><br><sub>Trimmomatic v0.32 · <a href="https://github.com/usadellab/Trimmomatic">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btu170">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-11-0-86-9x.svg" alt="11.0-86.9x"><br><sub>22.5× SE <code>.gz</code> · 18.9× PE <code>.gz</code> · 18.2× PE 8t (v0.3.0: 1.15–1.16× plain 8t, −20% RSS vs v0.2.0)</sub></td>
      <td><sub>14.43s → <b>1.29s</b> (SE <code>.gz</code>) · 13.95s → <b>2.66s</b> (PE <code>.gz</code>)</sub></td>
      <td><sub>2.43G → <b>30M</b> SE <code>.gz</code> (−53% vs v0.1, 0 VRAM)</sub></td>
      <td><sub>8/8 exact SHA-256 · no MT deadlock (rc=1)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/fastqc-fast/README.md">fastqc-fast</a></b><br><sub>FastQC v0.11.2 · <a href="https://github.com/s-andrews/FastQC">Code</a> · <a href="https://www.bioinformatics.babraham.ac.uk/projects/fastqc/">Site</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-8-33-4x.svg" alt="6.8-33.4x"><br><sub>72.3× SAM · 64.8× varlen · 62.9× 500k FQ (v0.3.0: 3.64× SAM, 1.50× SE 1t vs v0.2.0)</sub></td>
      <td><sub>4.27s → <b>0.059s</b> (SAM, 16t) · 5.35s → <b>0.085s</b> (500k)</sub></td>
      <td><sub>369M → <b>31M</b> (−12×, 0 VRAM)</sub></td>
      <td><sub>9/9 bit-exact · L→L−2 Q=10 varlen OK</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bbmerge-fast/README.md">bbmerge-fast</a></b><br><sub>BBTools BBMerge 38.94 · <a href="https://sourceforge.net/projects/bbmap/">Code</a> · <a href="https://doi.org/10.1371/journal.pone.0185056">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-2-13-1x.svg" alt="3.2-13.1x"><br><sub>3.6× 500k <code>.fq.gz</code> (10–13× CPU; 23–41× on 10k) · v0.2.0: 2.07× plain / 1.61× gz (1t) · −2.6× RSS (8t) vs v0.1.0</sub></td>
      <td><sub>3.22s → <b>0.89s</b> (500k <code>.fq.gz</code>, 16t) · 15.2s → <b>4.74s</b> (1t)</sub></td>
      <td><sub>515M → <b>5.0M</b> (−103× 1t) · 311M → <b>70M</b> (16t, 0 VRAM)</sub></td>
      <td><sub>100% seq/qual exact (18/18 verified, 99% agree, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/pear-fast/README.md">pear-fast</a></b><br><sub>PEAR v0.9.2 (v0.2.0) · <a href="https://cme.h-its.org/exelixis/web/software/pear/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btt593">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-9-2-30-3x.svg" alt="9.2-30.3x"><br><sub>30.3× 1t (+2.02× <code>.fq.gz</code> / +2.01× plain v0.2) · +1.40× 16t</sub></td>
      <td><sub>5.42s → <b>0.37s</b> (100k 16t) · 77.0s → <b>2.54s</b> (1t)</sub></td>
      <td><sub>114M → <b>19M</b> RAM 1t (0 VRAM)</sub></td>
      <td><sub>100.00% byte-exact SHA256 vs PEAR 0.9.2 (100k PE250)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-33-3-51-0x.svg" alt="33.3-51.0x"><br><sub>51.0× A5000 · 50.3× L40 vs 1t (100k PE 250bp) · 33.5× A5000 (200k PE 150bp)</sub></td>
      <td><sub>77.0s → <b>1.51s</b> (A5000) · <b>1.53s</b> (L40)</sub></td>
      <td><sub><b>0.26–0.48G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>10-way CPU=CU13=CU12 byte-exact</sub></td>
    </tr>
  </tbody>
</table>

## Genome comparison and assembly

[MUMmer](tools/mummer-fast/README.md) · [VSEARCH](tools/vsearch-fast/README.md) · [Jellyfish](tools/jellyfish-fast/README.md) · [KMC](tools/kmc-fast/README.md) · [Velvet](tools/velvet-fast/README.md) · [IDBA-UD](tools/idba-fast/README.md) · [SOAPdenovo2](tools/soapdenovo2-fast/README.md)

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/mummer-fast/README.md">mummer-fast</a></b><br><sub>MUMmer 3.22 / NUCmer 3.07 (5 tools, v0.2.0) · <a href="https://github.com/mummer4/mummer">Code</a> · <a href="https://doi.org/10.1186/gb-2004-5-2-r12">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-14-4-18-7x.svg" alt="14.4-18.7x"><br><sub>18.7× <code>nucmer</code> (+1.29× v0.2) · +1.83× <code>show-snps</code> · +1.32× <code>mummer</code></sub></td>
      <td><sub>10.3s → <b>0.55s</b> (5 Mb <code>nucmer</code>) · 8.94s → <b>0.62s</b> (<code>mummer</code>)</sub></td>
      <td><sub>82M → <b>106–111M</b> (16t parallel SA, 0 VRAM)</sub></td>
      <td><sub>38/38 byte-exact · 100% SNPs · bidir <code>.delta</code></sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/vsearch-fast/README.md">vsearch-fast</a></b><br><sub>VSEARCH 2.21.1 · <a href="https://github.com/torognes/vsearch">Code</a> · <a href="https://doi.org/10.7717/peerj.2584">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-0-62-8x.svg" alt="6.0-62.8x"><br><sub>12.2× <code>usearch_global</code> 1t · 2.52× <code>derep</code> 16t · v0.3.0: 1.54× <code>usearch_global</code> (1t) / 1.36× (16t) · 1.30× <code>derep</code> (8t) · 1.14× <code>cluster_fast</code> vs v0.2.0</sub></td>
      <td><sub>15.6s → <b>9.09s</b> (1t) · 2.97s → <b>1.32s</b> (16t)</sub></td>
      <td><sub>34–154M RAM (zero <code>libz</code>, 0 VRAM)</sub></td>
      <td><sub>8/8 SHA-256 bit-exact vs v0.1.0 (1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/jellyfish-fast/README.md">jellyfish-fast</a></b><br><sub>Jellyfish 2.3.0 (v0.2.0) · <a href="https://github.com/gmarcais/Jellyfish">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btr011">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-5-10-9x.svg" alt="6.5-10.9x"><br><sub>10.9× 1t / 6.5× 16t FASTQ · +3.25× <code>dump</code> · +2.58× <code>query</code> (v0.2)</sub></td>
      <td><sub>83.9s → <b>8.28s</b> (1t) · 8.94s → <b>1.37s</b> (16t)</sub></td>
      <td><sub>681 KB bin (0 VRAM)</sub></td>
      <td><sub>100.00% exact vs Jellyfish 2.3.0 (<code>diff=0</code>)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-18-4-22-7x.svg" alt="18.4-22.7x"><br><sub>22.7× A5000 · 20.4× L40 vs 1t (450 Mbp FASTQ <code>k=21 -C</code>)</sub></td>
      <td><sub>83.9s → <b>3.69s</b> (A5000) · <b>3.98s</b> (L40)</sub></td>
      <td><sub><b>1.8–2.0G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% bit-exact <code>.jf</code> SHA256 (CPU=CU13=CU12)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/kmc-fast/README.md">kmc-fast</a></b><br><sub>KMC 3.0.0 (v0.2.0) · <a href="https://github.com/refresh-bio/KMC">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btx304">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-4-9-42-6x.svg" alt="4.9-42.6x"><br><sub>42.6× <i>Aquifex</i> · +3.50× <code>kmc_dump</code> 16t · −58% RSS (v0.2)</sub></td>
      <td><sub>2.13s → <b>0.05s</b> (<i>Aquifex</i>) · 4.15s → <b>0.85s</b> (450M)</sub></td>
      <td><sub>728 KB bin (zero disk spill, 0 VRAM)</sub></td>
      <td><sub>100.00% exact (<code>diff=0</code>) across 30 cases + 5 subtools</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-7-8-9-1x.svg" alt="7.8-9.1x"><br><sub>9.1× A5000 · 7.8× L40 vs 1t (450 Mbp FASTQ <code>k=25</code>)</sub></td>
      <td><sub>22.36s → <b>2.47s</b> (A5000) · <b>2.85s</b> (L40)</sub></td>
      <td><sub><b>1.8–2.3G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% bit-exact <code>.kmc_pre/.kmc_suf</code> CPU=GPU</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/velvet-fast/README.md">velvet-fast</a></b><br><sub>Velvet v1.2.10 (<code>velveth</code> &amp; <code>velvetg</code>) · <a href="https://github.com/dzerbino/velvet">Code</a> · <a href="https://doi.org/10.1101/gr.074492.107">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-2-2-8x.svg" alt="2.2-2.8x"><br><sub>2.78× <code>shovill</code> · 2.62× <i>E. coli</i> PE 500k · 2.24× SE 1M (16t, default CPU)</sub></td>
      <td><sub>36.57s → <b>13.96s</b> (PE) · 22.53s → <b>8.11s</b> (<code>shovill</code>)</sub></td>
      <td><sub>0 VRAM (AVX-512 / AVX2)</sub></td>
      <td><sub>N50 11.8k vs 13.4k · max 44.3k · rec 99.1%</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-1-2-4x.svg" alt="2.1-2.4x"><br><sub>2.43× A5000 CU12 · 2.12× L40 CU13 (<i>E. coli</i> PE 500k)</sub></td>
      <td><sub>36.57s → <b>15.03s</b> (A5000) · <b>17.26s</b> (L40)</sub></td>
      <td><sub><b>0.89G</b> RAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>7/7 SHA-256 CPU=L40 CU13=A5000 CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/idba-fast/README.md">idba-fast</a></b><br><sub>IDBA-UD v1.1.1 (<code>idba_ud</code> &amp; <code>fq2fa</code>) · <a href="https://github.com/loneknightpy/idba">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bts174">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-9-12-0x.svg" alt="2.9-12.0x"><br><sub>12.0× <code>fq2fa</code> (2M RSS) · 2.85× <code>idba_ud</code> 16t (+34% vs v0.1, v0.2.0)</sub></td>
      <td><sub>0.24s → <b>0.02s</b> (<code>fq2fa</code>) · 7.97s → <b>2.80s</b> (<code>idba_ud</code>)</sub></td>
      <td><sub>20M → <b>2M</b> (<code>fq2fa</code>) · 314M RAM (0 VRAM)</sub></td>
      <td><sub>KMER31 J=99.81% · 100% prec · bit-exact vs v0.1</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-0-3-4x.svg" alt="3.0-3.4x"><br><sub>3.40× L40 CU12 · 3.09× A5000 CU12 (<code>shovill</code> <code>idba_ud</code>)</sub></td>
      <td><sub>27.5s → <b>8.09s</b> (L40) · <b>8.91s</b> (A5000)</sub></td>
      <td><sub><b>0.64G</b> RAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% SHA-256 CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/soapdenovo2-fast/README.md">soapdenovo2-fast</a></b><br><sub>SOAPdenovo2 v2.04 (<code>SOAPdenovo-63mer</code>) · <a href="https://github.com/aquaskyline/SOAPdenovo2">Code</a> · <a href="https://doi.org/10.1186/2047-217X-1-18">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-4-4-10-4x.svg" alt="4.4-10.4x"><br><sub>10.42× 16t / 10.05× 8t (250k PE100) · 10.38× <code>shovill</code> · v0.2.0</sub></td>
      <td><sub>4.81s → <b>0.48s</b> (8t) · <b>0.46s</b> (16t)</sub></td>
      <td><sub>825M → <b>75M</b> RAM (−11×, 0 VRAM)</sub></td>
      <td><sub>J-31=0.9941 · RC anchor fixed · bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-2-4-2x.svg" alt="3.2-4.2x"><br><sub>4.15× L40 CU13 (<i>E. coli</i> 500k) · 3.67× A5000 · 3.23× <code>shovill</code></sub></td>
      <td><sub>110.60s → <b>26.65s</b> (L40) · 12.53s → <b>3.88s</b> (L40)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256 CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
  </tbody>
</table>

## Mapping and transcript assembly

[minimap2](tools/minimap2-fast/README.md) · [STAR](tools/star-fast/README.md) · [Bowtie 1](tools/bowtie1-fast/README.md) · [GMAP](tools/gmap-fast/README.md) · [Cufflinks](tools/cufflinks-fast/README.md)

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/minimap2-fast/README.md">minimap2-fast</a></b><br><sub>minimap2 2.17 · <a href="https://github.com/lh3/minimap2">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bty191">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-1-2-0x.svg" alt="1.1-2.0x"><br><sub>1.86× <code>asm5</code> · 1.76× <code>ont</code> PAF · 1.31× <code>ont -c</code> · 1.02× <code>sr</code> PE · v0.3.0: 1.40× <code>hifi</code> / 1.37× <code>ont -c</code> &amp; <code>sr</code> PE (16t, −21–24% RSS) vs v0.2.0</sub></td>
      <td><sub>0.81s → <b>0.46s</b> (ONT PAF) · 2.24s → <b>1.73s</b> (<code>sr</code>)</sub></td>
      <td><sub>620M → <b>259M</b> ONT <code>-c</code> (−58%, 0 VRAM)</sub></td>
      <td><sub>97.5–98.5% / 100% strand · bit-exact vs v0.1</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-4-8-8-8x.svg" alt="4.8-8.8x"><br><sub>8.79× <code>map-hifi</code> · 6.43× <code>map-ont</code> (A5000; 7.98×/6.15× L4) · 2.17× <code>sr</code> PE SAM</sub></td>
      <td><sub>9.67s → <b>1.10s</b> (HiFi) · 10.7s → <b>1.66s</b> (ONT)</sub></td>
      <td><sub><b>0.40–1.01G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact across L4/A5000/L40</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/star-fast/README.md">star-fast</a></b><br><sub>STAR 2.7.1a (<code>STAR</code> spliced RNA-seq) · <a href="https://github.com/alexdobin/STAR">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bts635">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-13-4-34-2x.svg" alt="13.4-34.2x"><br><sub>v0.3.0: 3.05× SE 16t (50.8× stk) · 2.57× PE 16t (~205× stk) · 2.36× <code>.fq.gz</code> · 1.97× BAM vs v0.2.0</sub></td>
      <td><sub>59.9s → <b>0.89s</b> (PE) · 8.90s → <b>0.46s</b> (idx)</sub></td>
      <td><sub>2.76G → <b>193M</b> RAM (−14.3×, 0 VRAM)</sub></td>
      <td><sub>SJ rec 0.9997 · Gene r=0.9972 · bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-16-1-19-9x.svg" alt="16.1-19.9x"><br><sub>19.9× H100 · 16.4× A5000 · 16.1× L40 (PE 100k pairs; 1.37× over 1t CPU on L40)</sub></td>
      <td><sub>34.6s → <b>1.74s</b> (H100) · <b>2.11s</b> (A5000) · <b>2.15s</b> (L40)</sub></td>
      <td><sub>2.91G → <b>474–501M</b> RAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (L40/A5000/H100)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/bowtie1-fast/README.md">bowtie1-fast</a></b><br><sub>Bowtie 1 v0.12.7 (<code>bowtie</code> &amp; <code>bowtie-build</code>) · <a href="https://github.com/BenLangmead/bowtie">Code</a> · <a href="https://doi.org/10.1186/gb-2009-10-3-r25">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-3-5-2x.svg" alt="2.3-5.2x"><br><sub>5.19× <code>-v 0</code> 16t / <code>-v 2</code> 1t · 4.96× <code>bowtie-build</code> · 3.53× <code>-n 2</code> 16t · v0.2.0: 2.55× PE <code>-v 2</code> (1t) · 1.46× (8t) · 1.27× SE <code>-v 0</code> (16t) vs v0.1.0</sub></td>
      <td><sub>3.53s → <b>0.68s</b> (1M <code>-v 0</code>) · 3.37s → <b>0.68s</b> (build)</sub></td>
      <td><sub>9M → <b>56M</b> RAM (0 VRAM, AVX-512 / AVX2)</sub></td>
      <td><sub>100.00% mapped · bidir <code>.ebwt</code> <code>diff=0</code></sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-13-3-21-0x.svg" alt="13.3-21.0x"><br><sub>21.0× A5000 / 18.8× L40 (<code>-v 2</code> vs 1t) · 15.2× A5000 (<code>-n 2</code> vs 1t)</sub></td>
      <td><sub>29.82s → <b>1.42s</b> (A5000) · 22.16s → <b>1.46s</b> (A5000)</sub></td>
      <td><sub><b>0.25–0.63G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100.000% SHA-256 CPU=L40=A5000 CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/gmap-fast/README.md">gmap-fast</a></b><br><sub>GMAP / GSNAP 2019-09-12 · <a href="http://research-pub.gene.com/gmap/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bti310">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-2-19-8x.svg" alt="1.2-19.8x"><br><sub>41.6× 1t / 16.4× 16t <code>gmap</code> · v0.3.0: 3.25× <code>gmap</code> 16t / 1.77× <code>gsnap</code> SE vs v0.2.0</sub></td>
      <td><sub>14.99s → <b>0.36s</b> (1t) · 1.31s → <b>0.08s</b> (16t)</sub></td>
      <td><sub>448M → <b>226M</b> RAM (0 VRAM)</sub></td>
      <td><sub>gmap jF1=99.74% · gsnap jF1=97.83% (1 FP)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-0-3-1-3x.svg" alt="0.3-1.3x"><br><sub>1.32× CU12 / 1.22× CU13 SE · 0.51× PE (H2D/D2H, CPU default)</sub></td>
      <td><sub>2.37s → <b>1.79s</b> (A40 SE)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device cuda</code>)</sub></td>
      <td><sub>100% SHA-256 CPU=CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/cufflinks-fast/README.md">cufflinks-fast</a></b><br><sub>Cufflinks v2.2.1 · <a href="https://github.com/cole-trapnell-lab/cufflinks">Code</a> · <a href="https://doi.org/10.1038/nbt.1621">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-12-1-19-8x.svg" alt="12.1-19.8x"><br><sub>19.8× SAM / 17.7× BAM (<code>-G</code>) · 12.8× SAM / 12.1× BAM (de novo) · v0.2.0</sub></td>
      <td><sub>3.36s → <b>0.17s</b> (SAM) · 2.55s → <b>0.20s</b> (de novo)</sub></td>
      <td><sub>39.4M → <b>19.0M</b> RAM (0 VRAM)</sub></td>
      <td><sub>r=0.999107 · <code>-u</code> rescue EM · bit-exact vs v0.1.0</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-1x.svg" alt="2.1x"><br><sub>2.1× L40 CU13 (200k spliced PE BAM <code>-G</code>)</sub></td>
      <td><sub>1.84s → <b>0.88s</b> (L40)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256==CPU</sub></td>
    </tr>
  </tbody>
</table>

## Sequence features and annotation

[ARAGORN](tools/aragorn-fast/README.md) · [Barrnap](tools/barrnap-fast/README.md) · [Glimmer](tools/glimmer3-fast/README.md) · [FIMO](tools/fimo-fast/README.md) · [MinCED](tools/minced-fast/README.md) · [PILER-CR](tools/pilercr-fast/README.md) · [gffread](tools/gffread-fast/README.md)

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/aragorn-fast/README.md">aragorn-fast</a></b><br><sub>ARAGORN v1.2.36 (v0.2.0) · <a href="http://www.ansikte.se/ARAGORN/">Code</a> · <a href="https://doi.org/10.1093/nar/gkh152">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-16-9-69-9x.svg" alt="16.9-69.9x"><br><sub>69.9× introns · +1.33× bact / +1.28× <code>-mt</code> (v0.2)</sub></td>
      <td><sub>22.2s → <b>0.55s</b> (63M meta) · 5.59s → <b>0.08s</b> (archaea <code>-i</code>)</sub></td>
      <td><sub>2M → <b>7–73M</b> RAM (0 VRAM)</sub></td>
      <td><sub>36/36 exact 0B diff (Prokka <code>-w</code>, <code>-q</code>, <code>-mt</code>, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/barrnap-fast/README.md">barrnap-fast</a></b><br><sub>Barrnap 0.9 (v0.2.0) · <a href="https://github.com/tseemann/barrnap">Code</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-7-58-1x.svg" alt="5.7-58.1x"><br><sub>9.6× <code>bac</code> (+1.50× v0.2, −40% RSS) · +1.40× <code>arc</code> · +1.37× <code>euk</code></sub></td>
      <td><sub>1.39s → <b>0.15s</b> (E. coli, 16t) · 51.1s → <b>0.88s</b> (56M)</sub></td>
      <td><sub>3.16G → <b>251M</b> RAM (−12.6×, 0 VRAM)</sub></td>
      <td><sub>100% hits across 4 kingdoms (264/264 0bp diff, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/glimmer3-fast/README.md">glimmer3-fast</a></b><br><sub>Glimmer 3.02 (5 tools, v0.2.0) · <a href="https://ccb.jhu.edu/software/glimmer/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btm009">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-14-4-92-5x.svg" alt="14.4-92.5x"><br><sub>92.5× <code>build-icm</code> · +1.94× 20m <code>glimmer3 -l</code> · +1.85× 5m (v0.2)</sub></td>
      <td><sub>104.3s → <b>1.13s</b> (<code>build-icm</code>) · 35.4s → <b>0.78s</b> (5 Mbp)</sub></td>
      <td><sub>11–337M RAM (zero <code>libstdc++</code>, 0 VRAM)</sub></td>
      <td><sub>bidir <code>.icm</code> · 98.8–99.5% stop · 1t=16t</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/fimo-fast/README.md">fimo-fast</a></b><br><sub>MEME 4.11 (v0.2.0) · <a href="https://meme-suite.org/">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btr064">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-22-4-445x.svg" alt="22.4-445x"><br><sub>445× <code>fimo</code> DNA (+1.77× v0.2) · +1.78× <code>mast</code> · −33% RSS</sub></td>
      <td><sub>467s → <b>1.05s</b> (50 motifs × 37.9M) · 38.0s → <b>0.31s</b></sub></td>
      <td><sub>4–294M → <b>98–142M</b> RAM (0 VRAM)</sub></td>
      <td><sub>99.1–99.9% recall · r=0.99998 · 1t=16t</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-46-299x.svg" alt="46-299x"><br><sub>299× <code>fimo</code> E2E (3,797× GPU scan) · 49× prot · 46× <code>mast</code> (L40/L4/A5000)</sub></td>
      <td><sub>467s → <b>1.56s</b> (0.12s scan L40) · 58.9s → <b>1.15s</b></sub></td>
      <td><sub><b>0.24–0.48G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 exact (14/14 configs)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/minced-fast/README.md">minced-fast</a></b><br><sub>MinCED 0.4.2 (v0.2.0) · <a href="https://github.com/ctSkennerton/minced">Code</a> · <a href="https://doi.org/10.1186/1471-2105-8-209">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-19-9-38-5x.svg" alt="19.9-38.5x"><br><sub>38.5× 111M (+1.53× 1t / +1.17× 16t v0.2) · 22.1× 2.9M</sub></td>
      <td><sub>7.02s → <b>0.18s</b> (111M 16t) · 0.62s → <b>0.028s</b> (2.9M)</sub></td>
      <td><sub>1.41G → <b>108M</b> RAM (−13×, 0 VRAM)</sub></td>
      <td><sub>100% byte-exact vs Java MinCED (7 genomes + 111M)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-9-7-10-8x.svg" alt="9.7-10.8x"><br><sub>10.8× A5000 · 9.7× L40 (111.3 Mbp metagenome incl. CUDA init)</sub></td>
      <td><sub>7.02s → <b>0.65s</b> (A5000) · <b>0.72s</b> (L40)</sub></td>
      <td><sub><b>0.32–0.54G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>10-way CPU=CU13=CU12 byte-exact</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/pilercr-fast/README.md">pilercr-fast</a></b><br><sub>PILER-CR v1.06 (v0.2.0) · <a href="https://www.drive5.com/pilercr/">Code</a> · <a href="https://doi.org/10.1186/1471-2105-8-18">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-21-2-64-4x.svg" alt="21.2-64.4x"><br><sub>64.4× meta (+2.57× 1t / +4.42× scan v0.2) · −32.5% <code>.gz</code> RSS</sub></td>
      <td><sub>18.68s → <b>0.29s</b> (99.5M 16t) · 1.04s → <b>0.049s</b> (2.9M)</sub></td>
      <td><sub>142M → <b>99M</b> RAM (0 VRAM)</sub></td>
      <td><sub>49/49 (100%) recall &amp; exact consensus · 0/80 FPs</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-13-8-16-7x.svg" alt="13.8-16.7x"><br><sub>16.7× L40 · 15.1× A5000 · 13.8× A40 (99.5 Mbp metagenome)</sub></td>
      <td><sub>18.68s → <b>1.12s</b> (L40) · <b>1.24s</b> (A5000)</sub></td>
      <td><sub>257–278M RSS (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>CPU=CU13=CU12 byte-exact (L40/A5000/A40)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/gffread-fast/README.md">gffread-fast</a></b><br><sub>Cufflinks v2.2.1 (<code>gffread</code> &amp; <code>cuffcompare</code>) · <a href="https://github.com/gpertea/gffread">Code</a> · <a href="https://doi.org/10.12688/f1000research.23297.2">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-0-16-4x.svg" alt="5.0-16.4x"><br><sub>16.39× <code>cuffcompare</code> 50k · 5.42× 100k <code>-w/-x/-y</code> · 5.06× 50k (v0.2.0)</sub></td>
      <td><sub>3.85s → <b>0.71s</b> (100k) · 11.64s → <b>0.71s</b> (<code>cc</code>)</sub></td>
      <td><sub>304M → <b>154M</b> RAM (−49%, 0 VRAM)</sub></td>
      <td><sub>50k/50k exact · bit-exact vs v0.1.0</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-1-9-2-0x.svg" alt="1.9-2.0x"><br><sub>2.01× A5000 CU12 · 1.89× L40 CU13 (100k <code>-w/-x/-y</code>)</sub></td>
      <td><sub>3.03s → <b>1.51s</b> (A5000) · <b>1.60s</b> (L40)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256 CPU=L40 CU13=A5000 CU12</sub></td>
    </tr>
  </tbody>
</table>

## Files, intervals and variants

[Picard](tools/picard-fast/README.md) · [BEDOPS](tools/bedops-fast/README.md) · [BCFtools](tools/bcftools-fast/README.md) · [CDBFASTA](tools/cdbfasta-fast/README.md) · [VarScan](tools/varscan-fast/README.md)

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/picard-fast/README.md">picard-fast</a></b><br><sub>Picard 2.23.4 (9 tools) · <a href="https://github.com/broadinstitute/picard">Code</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-8-9-33-3x.svg" alt="8.9-33.3x"><br><sub>10.3× <code>MarkDuplicates</code> · 9.5× <code>SortSam</code> · 33.3× metrics (16t) · v0.2.0: 1.35× RG (8t) · 1.12× SortSam (16t) · −22% RG RSS vs v0.1.0</sub></td>
      <td><sub>11.9s → <b>1.16s</b> (MarkDup) · 3.93s → <b>0.118s</b> (AlignMetrics)</sub></td>
      <td><sub>3.82G → <b>32–74M</b> (−51–118×, 0 VRAM)</sub></td>
      <td><sub>100% exact (20/20 verified · bidir <code>.bai</code>)</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bedops-fast/README.md">bedops-fast</a></b><br><sub>BEDOPS 2.4.1 (5 tools) · <a href="https://github.com/bedops/bedops">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bts277">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-16-4-36-7x.svg" alt="16.4-36.7x"><br><sub>40.3× <code>bedmap</code> · 31.6× <code>-u</code> · 24.5× <code>-i</code> (v0.3.0: 1.36–1.47× 16t vs v0.2.0)</sub></td>
      <td><sub>1.19s → <b>0.027s</b> (<code>bedmap</code> 500K) · 0.63s → <b>0.036s</b> (<code>sort-bed</code>)</sub></td>
      <td><sub>35M → <b>29M</b> <code>-i</code> · 39–53M RAM (0 VRAM)</sub></td>
      <td><sub>EXACT · <code>--kth 0.0</code> fixed · <code>#11B</code> exact</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bcftools-fast/README.md">bcftools-fast</a></b><br><sub>bcftools 1.13 (10 subcmds) · <a href="https://github.com/samtools/bcftools">Code</a> · <a href="https://doi.org/10.1093/gigascience/giab008">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-7-18-3x.svg" alt="6.7-18.3x"><br><sub>9.40× <code>view gz</code> · 9.29× <code>index</code> · 8.23× <code>filter</code> · 7.27× <code>stats</code> (8t) · v0.3.0: 2.04× <code>bcf→vcf</code> (1t) / 1.50× (8t) · 1.40× <code>view flt</code> (8t) · 1.24× <code>view gz</code> (16t) vs v0.2.0</sub></td>
      <td><sub>0.94s → <b>0.10s</b> (<code>view</code>) · 0.65s → <b>0.07s</b> (<code>csi</code>)</sub></td>
      <td><sub>26M → <b>19M</b> <code>bcf→vcf</code> (−27%, 0 VRAM)</sub></td>
      <td><sub>100% EXACT (AF bin drift fixed) · bidir CSI</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/cdbfasta-fast/README.md">cdbfasta-fast</a></b><br><sub>CDBFASTA v0.99 &amp; CDBYANK v0.981 · <a href="https://github.com/gpertea/cdbfasta">Code</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-6-7-40-6x.svg" alt="6.7-40.6x"><br><sub>40.6× SwissProt <code>-m</code> (3M keys) · 12.0× 575k · 6.7× 2M FASTQ · 3.5× <code>cdbyank</code> (16t) · v0.2.0: 1.85× FASTQ / 1.78× FASTA CPU · 1.94× <code>-i</code> (8t) vs v0.1.0</sub></td>
      <td><sub>21.13s → <b>0.52s</b> (<code>-m</code>) · 1.68s → <b>0.14s</b> (575k)</sub></td>
      <td><sub>0 VRAM (AVX-512 / AVX2)</sub></td>
      <td><sub>100.00% BIT-EXACT <code>.cidx</code> &amp; <code>cdbyank</code> + bidir stock</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-3-0-3-6x.svg" alt="3.0-3.6x"><br><sub>3.6× L40 / 3.3× A5000 2M FASTQ · 3.0× A5000 575k</sub></td>
      <td><sub>3.36s → <b>0.94s</b> (L40) · 1.68s → <b>0.56s</b> (A5000)</sub></td>
      <td><sub><b>0.34G</b> VRAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100.00% BIT-EXACT Stock=CPU=CU13=CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/varscan-fast/README.md">varscan-fast</a></b><br><sub>VarScan 2 v2.3.7 (zero-JVM) · <a href="https://dkoboldt.github.io/varscan/">Code</a> · <a href="https://doi.org/10.1101/gr.129684.111">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-44-549x.svg" alt="44-549x"><br><sub>549.3× indel · 440.8× cns · 434.5× snp · 386.7× <code>somatic</code> (16t, v0.2.0)</sub></td>
      <td><sub>16.48s → <b>0.03s</b> (indel) · 17.38s → <b>0.04s</b> (snp)</sub></td>
      <td><sub>1.56G → <b>70M</b> RAM (−22×, 0 VRAM)</sub></td>
      <td><sub>100% SHA-256 == Java 2.3.7 (US locale)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-14-2-32-9x.svg" alt="14.2-32.9x"><br><sub>32.9× A5000 / 25.9× L40 (500k×4s) · 28.0× A5000 (2M)</sub></td>
      <td><sub>34.72s → <b>1.06s</b> (A5000) · 42.76s → <b>1.53s</b> (A5000)</sub></td>
      <td><sub><b>0.28–0.51G</b> RAM (<code>--device gpu</code> CUDA 13/12)</sub></td>
      <td><sub>100% SHA-256 Stock=CPU=L40=A5000</sub></td>
    </tr>
  </tbody>
</table>

## Read processing and mapping

[fastp](tools/fastp-fast/README.md) · [BBDuk](tools/bbduk-fast/README.md) · [BWA-MEM](tools/bwamem-fast/README.md) · [Bowtie 2](tools/bowtie2-fast/README.md) · [SNAP](tools/snap-fast/README.md) · [SAMtools](tools/samtools-fast/README.md) · [BamTools](tools/bamtools-fast/README.md)

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b><a href="tools/fastp-fast/README.md">fastp-fast</a></b><br><sub>fastp v0.23.1 · <a href="https://github.com/OpenGene/fastp">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/bty560">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-8-18-4x.svg" alt="3.8-18.4x"><br><sub>8.88× PE 1t · 6.87× PE 16t · 2.21× PE <code>.gz</code> · v0.3.0: −8–32% RSS, 1.07–1.09× user CPU vs v0.2.0</sub></td>
      <td><sub>7.01s → <b>1.02s</b> (1t) · 1.86s → <b>0.32s</b> (16t)</sub></td>
      <td><sub>1.65G → <b>6.3M</b> (1t) · 291M → <b>184M</b> <code>.gz</code> (−37%)</sub></td>
      <td><sub>100% exact SHA-256 · both-failed <code>--failed_out</code></sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bbduk-fast/README.md">bbduk-fast</a></b><br><sub>BBTools BBDuk 38.94 · <a href="https://sourceforge.net/projects/bbmap/">Code</a> · <a href="https://doi.org/10.1371/journal.pone.0185056">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-3-6-5-2x.svg" alt="3.6-5.2x"><br><sub>5.2× 1M PE adapt+qtrim (16t; 8–22× on 30k) · 4.7× PhiX · v0.2.0: −13.5% PhiX / −7.3% PE CPU (8t) · −22% qtrim RSS vs v0.1.0</sub></td>
      <td><sub>3.43s → <b>0.66s</b> (1M PE, 16t) · 11.2s → <b>2.39s</b> (PhiX, 1t)</sub></td>
      <td><sub>711M → <b>115M</b> (−6.2×) · 367M → <b>5M</b> (1t, −73×)</sub></td>
      <td><sub>100% byte-exact <code>cmp</code> (23/23 verified, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/bwamem-fast/README.md">bwamem-fast</a></b><br><sub>BWA 0.7.17-r1188 · <a href="https://github.com/lh3/bwa">Code</a> · <a href="https://arxiv.org/abs/1303.3997">Paper</a></sub></td>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-2-2-3x.svg" alt="2.2-2.3x"><br><sub>vs <code>bwa mem</code> 16 thr · GPU seeding (A5000)</sub></td>
      <td><sub>44.7s → <b>19.8s</b> (500k PE pairs, GRCh38, A5000)</sub></td>
      <td><sub>6.30G → <b>6.99G</b> RAM + 8.0G VRAM</sub></td>
      <td><sub>999,958/999,958 SAM records identical</sub></td>
    </tr>
    <tr>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-5-2-7x.svg" alt="2.5-2.7x"><br><sub>5.95× SE · 4.66× PE (16t, 10Mb) · 1.94× <code>index</code> · CPU default · v0.3.0: 1.18× PE (1t/8t/16t) · 1.17× SE vs v0.2.0</sub></td>
      <td><sub>5.24s → <b>0.88s</b> (SE) · 7.87s → <b>1.69s</b> (PE)</sub></td>
      <td><sub>153M → <b>148M</b> SE · 187M → <b>179M</b> PE (0 VRAM)</sub></td>
      <td><sub>100% byte-identical SAM + 5/5 index files</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/bowtie2-fast/README.md">bowtie2-fast</a></b><br><sub>Bowtie 2 v2.4.2 · <a href="https://github.com/BenLangmead/bowtie2">Code</a> · <a href="https://doi.org/10.1038/nmeth.1923">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-4-11-3x.svg" alt="5.4-11.3x"><br><sub>6.53× <code>build</code> (2.43× v0.1) · 6.09× PE 1t · 4.05× SE 1t · v0.3.0: 1.17× local / 1.10× PE (8t) · −24% PE RSS vs v0.2.0</sub></td>
      <td><sub>2.18s → <b>0.33s</b> (<code>build</code> 16t) · 45.9s → <b>7.53s</b> (PE 1t)</sub></td>
      <td><sub>143M → <b>57M</b> PE (0 VRAM)</sub></td>
      <td><sub>99.97–100% map% · bit-exact vs v0.1.0</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/snap-fast/README.md">snap-fast</a></b><br><sub>SNAP v1.0beta.17 · <a href="https://github.com/amplab/snap">Code</a> · <a href="https://arxiv.org/abs/1111.5572">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-2-0-2-7x.svg" alt="2.0-2.7x"><br><sub>2.65× SE 16t (1.98× 1t) · 2.41× PE 1t · 2.31× PE 16t</sub></td>
      <td><sub>0.28s → <b>0.10s</b> (SE) · 0.38s → <b>0.17s</b> (PE)</sub></td>
      <td><sub>192M → <b>88M</b> RAM (0 VRAM)</sub></td>
      <td><sub>100.00% SE/PE mapped · acc@5bp=100.00%</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-1-1x.svg" alt="1.1x"><br><sub>1.05× vs CPU 16t (A5000, 100k SE)</sub></td>
      <td><sub>1.75s → <b>1.67s</b> (A5000)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256==CPU</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/samtools-fast/README.md">samtools-fast</a></b><br><sub>samtools 1.7 · <a href="https://github.com/samtools/samtools">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btp352">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-2-15-9x.svg" alt="5.2-15.9x"><br><sub>55.0× <code>faidx</code> · 15.8× <code>depth</code> · 1.71× <code>index</code> · 1.46× <code>fastq</code> · v0.3.0: 1.45× <code>depth</code> (8t) / 1.42× (16t) · 1.20× <code>index</code> (16t) vs v0.2.0</sub></td>
      <td><sub>0.55s → <b>0.01s</b> (<code>faidx</code>) · 4.43s → <b>0.28s</b> (<code>depth</code>)</sub></td>
      <td><sub>166M → <b>37M</b> <code>view -b</code> (−4.5×) · <b>6M</b> <code>faidx</code> (0 VRAM)</sub></td>
      <td><sub>100% byte-exact · <code>quickcheck</code> + <code>--simd</code></sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/bamtools-fast/README.md">bamtools-fast</a></b><br><sub>BamTools v2.3.0 · <a href="https://github.com/pezmaster31/bamtools">Code</a> · <a href="https://doi.org/10.1093/bioinformatics/btr174">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-3-67-3x.svg" alt="1.3-67.3x"><br><sub>67.3× <code>cov</code> · 17.7× <code>sort</code> · 16.9× <code>filter</code> · 6.6× <code>stats</code> (1.3× 1t)</sub></td>
      <td><sub>11.44s → <b>0.17s</b> · 0.66s → <b>0.10s</b></sub></td>
      <td><sub>4M → <b>2M</b> (1t) / <b>8M</b> (16t, 0 VRAM)</sub></td>
      <td><sub>100% BYTE-EXACT (stats/count/fa/fq/sam/filter)</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-0-5-0-8x.svg" alt="0.5-0.8x"><br><sub>0.54× stats · 0.81× filter vs CPU (A5000, CPU default)</sub></td>
      <td><sub>0.91s → <b>1.70s</b> · 1.78s → <b>2.20s</b></sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% BYTE-EXACT==CPU</sub></td>
    </tr>
  </tbody>
</table>

## Assembly and RNA-seq

[ABySS](tools/abyss-fast/README.md) · [Canu](tools/canu-fast/README.md) · [SGA](tools/sga-fast/README.md) · [kallisto](tools/kallisto-fast/README.md) · [Cuffdiff](tools/cuffdiff-fast/README.md)

<table>
  <thead>
    <tr>
      <th><sub>Tool &amp; Original Version</sub></th>
      <th><sub>Mode</sub></th>
      <th><sub>Speedup</sub></th>
      <th><sub>Time (Old → New)</sub></th>
      <th><sub>Memory / VRAM</sub></th>
      <th><sub>Parity</sub></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2"><b><a href="tools/abyss-fast/README.md">abyss-fast</a></b><br><sub>ABySS v1.5.2 (<code>ABYSS</code>) · <a href="https://github.com/bcgsc/abyss">Code</a> · <a href="https://doi.org/10.1101/gr.089532.108">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-7-4-8-3x.svg" alt="7.4-8.3x"><br><sub>8.34× <code>ecoli_pe500k</code> · 7.71× <code>ecoli_se1m</code> · 8.12× <code>shovill_pe50k</code></sub></td>
      <td><sub>79.53s → <b>9.53s</b> · 33.73s → <b>4.16s</b></sub></td>
      <td><sub>642M → <b>387M</b> RAM (-40% vs stk, 0 VRAM)</sub></td>
      <td><sub>J=0.9769 P=0.9974 · N50 19005==stock</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-2-8-3-2x.svg" alt="2.8-3.2x"><br><sub>3.16× L40 CU13 · 3.11× A5000 CU12 (<code>ecoli_pe500k</code>)</sub></td>
      <td><sub>103.72s → <b>32.82s</b> (L40) · <b>33.32s</b> (A5000)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256 CPU=L40 CU13=A5000 CU12</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/canu-fast/README.md">canu-fast</a></b><br><sub>Canu v1.4 · <a href="https://github.com/marbl/canu">Code</a> · <a href="https://doi.org/10.1101/gr.215087.116">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-15-1-23-2x.svg" alt="15.1-23.2x"><br><sub>23.2× 16t / 15.1× 8t (<code>pb500k</code>, 0.001% est. err)</sub></td>
      <td><sub>283.17s → <b>12.22s</b> (16t) · <b>18.79s</b> (8t)</sub></td>
      <td><sub>2.01G → <b>457M</b> RAM (0 VRAM)</sub></td>
      <td><sub>5 ctgs 510k · k21 J=0.9975 · corr 0.943</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-5-0x.svg" alt="5.0x"><br><sub>5.0× vs stock (A5000, overlap 1.33×; slower than EPYC CPU)</sub></td>
      <td><sub>283.17s → <b>56.23s</b> (ovl <b>2.39s</b>)</sub></td>
      <td><sub><b>207M</b> VRAM (<code>--device cuda</code>)</sub></td>
      <td><sub>Identical metrics vs CPU</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/sga-fast/README.md">sga-fast</a></b><br><sub>SGA v0.10.13 · <a href="https://github.com/jts/sga">Code</a> · <a href="https://doi.org/10.1101/gr.126953.111">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-1-3-13-4x.svg" alt="1.3-13.4x"><br><sub>13.36× <code>overlap</code> · 2.40× <code>assemble -t 16</code> · 5.19× e2e 16t (3.51× 1t)</sub></td>
      <td><sub>10.42s → <b>2.01s</b> (16t) · 32.94s → <b>9.37s</b> (1t)</sub></td>
      <td><sub>220M → <b>94M</b> RAM (0 VRAM)</sub></td>
      <td><sub>1 contig 199.8k vs 199.9k · k31 J=0.9993</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-0-8-1-0x.svg" alt="0.8-1.0x"><br><sub>0.87× vs 16t (200k overlap; IO/gzip bound)</sub></td>
      <td><sub>1.61s → <b>1.84s</b> (CU12) · <b>1.95s</b> (CU13)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256 edges==CPU</sub></td>
    </tr>
    <tr>
      <td><b><a href="tools/kallisto-fast/README.md">kallisto-fast</a></b><br><sub>kallisto v0.43.0 (v0.2.0) · <a href="https://github.com/pachterlab/kallisto">Code</a> · <a href="https://doi.org/10.1038/nbt.3519">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-5-5-9-9x.svg" alt="5.5-9.9x"><br><sub>9.9× SE · 6.7× PE · +1.44× SE / +1.32× PE 16t (v0.2)</sub></td>
      <td><sub>1.73s → <b>0.26s</b> (500k PE) · 25.7s → <b>3.89s</b> (<code>index</code>)</sub></td>
      <td><sub>548M → <b>269M</b> RAM (−51%, 0 VRAM)</sub></td>
      <td><sub>100% pseudoaligned (r=0.9999998, 1t=16t)</sub></td>
    </tr>
    <tr>
      <td rowspan="2"><b><a href="tools/cuffdiff-fast/README.md">cuffdiff-fast</a></b><br><sub>Cufflinks v2.2.1 (<code>cuffdiff</code> / <code>cuffquant</code> / <code>cuffnorm</code>) · <a href="https://github.com/cole-trapnell-lab/cufflinks">Code</a> · <a href="https://doi.org/10.1038/nbt.2450">Paper</a></sub></td>
      <td><sub>🟢 <b>CPU</b></sub></td>
      <td><img height="20" src="assets/badges/cpu-174-2182x.svg" alt="174-2182x"><br><sub>295.8× 16t / 58.3× 1t (2M PE) · 124.9× <code>-b</code> · 2182× <code>.cxb</code> · v0.2.0</sub></td>
      <td><sub>117.43s → <b>0.40s</b> (16t) · 141.96s → <b>1.14s</b> (<code>-b</code>)</sub></td>
      <td><sub>227.5M → <b>211.4M</b> RAM (0 VRAM)</sub></td>
      <td><sub>Gene AUC=1.0000 · Iso 0.9716&gt;0.9669 · bit-exact</sub></td>
    </tr>
    <tr>
      <td><sub>🟠 <b>GPU</b></sub></td>
      <td><img height="20" src="assets/badges/gpu-16-8-65-3x.svg" alt="16.8-65.3x"><br><sub>65.3× CU13 · 16.8× CU12 (A5000, ctx-init bound)</sub></td>
      <td><sub>109.11s → <b>1.67s</b> (CU13) · <b>6.49s</b> (CU12)</sub></td>
      <td><sub>CUDA 13/12 (<code>--device gpu</code>)</sub></td>
      <td><sub>100% SHA-256==CPU</sub></td>
    </tr>
  </tbody>
</table>

## Additional wrappers

| Wrapper | Upstream CLI Syntax Supported | Underlying `fastbio` Binary |
| :--- | :--- | :--- |
| `wrappers/grasp` | `grasp predict ...` | `grasp-fast` |
| `wrappers/bwa` | `bwa index ref.fa` and `bwa mem -t 16 [-R RG] ref.fa r1.fq.gz [r2.fq.gz] > out.sam` (identical SAM and index files to BWA 0.7.17; also `--device auto\|cuda\|cpu`, `--info`) | `bwamem-fast` |
