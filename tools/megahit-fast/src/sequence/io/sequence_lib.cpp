//
// Created by vout on 6/29/19.
//

#include "sequence_lib.h"
#include <omp.h>
#include <sys/stat.h>
#include <cstdio>
#include "async_sequence_reader.h"

void SequenceLibCollection::Build(const std::string &lib_file,
                                  const std::string &out_prefix) {
  std::ifstream lib_config(lib_file);

  if (!lib_config.is_open()) {
    xfatal("File to open read_lib file: {}\n", lib_file.c_str());
  }

  std::ofstream bin_file(out_prefix + ".bin",
                         std::ofstream::binary | std::ofstream::out);

  std::string metadata;
  std::string type;
  std::string file_name1;
  std::string file_name2;

  int64_t total_reads = 0;
  int64_t total_bases = 0;

  std::vector<SequenceLib> libs;

  while (std::getline(lib_config, metadata)) {
    lib_config >> type;
    std::unique_ptr<BaseSequenceReader> reader;
    if (type == "pe") {
      lib_config >> file_name1 >> file_name2;
      reader.reset(new PairedFastxReader(file_name1, file_name2));
    } else if (type == "se") {
      lib_config >> file_name1;
      reader.reset(new FastxReader(file_name1));
    } else if (type == "interleaved") {
      lib_config >> file_name1;
      reader.reset(new FastxReader(file_name1));
    } else {
      xerr("Cannot identify read library type {}\n", type.c_str());
      xfatal("Valid types: pe, se, interleaved\n");
    }

    int64_t begin_index = total_reads;
    unsigned max_read_len = 0;

    AsyncSequenceReader async_reader(reader.get());

    while (true) {
      const auto &seq_batch = async_reader.Next();
      if (seq_batch.seq_count() == 0) {
        break;
      }

      total_reads += seq_batch.seq_count();
      total_bases += seq_batch.base_count();
      seq_batch.WriteSequences(bin_file);
      max_read_len = std::max(max_read_len, seq_batch.max_length());
    }

    if (type == "pe" && (total_reads - begin_index) % 2 != 0) {
      xerr("PE library number of reads is odd: {}!\n",
           total_reads - begin_index);
      xfatal("File(s): {s}\n", metadata.c_str());
    }

    if (type == "interleaved" && (total_reads - begin_index) % 2 != 0) {
      xerr("PE library number of reads is odd: {}!\n",
           total_reads - begin_index);
      xfatal("File(s): {s}\n", metadata.c_str());
    }

    xinfo("Lib {} ({s}): {s}, {} reads, {} max length\n", libs.size(),
          metadata.c_str(), type.c_str(), total_reads - begin_index,
          max_read_len);

    libs.emplace_back(nullptr, begin_index, total_reads, max_read_len,
                      type != "se", metadata);
    std::getline(lib_config, metadata);  // eliminate the "\n"
  }

  std::ofstream lib_info_file(out_prefix + ".lib_info");
  lib_info_file << total_bases << ' ' << total_reads << '\n';

  for (auto &lib : libs) {
    lib.DumpMetadata(lib_info_file);
  }
  lib_info_file.close();
}

void SequenceLibCollection::Read(SeqPackage *pkg, bool reverse_seq) {
  std::ifstream lib_info_file(path_ + ".lib_info");
  int64_t total_bases, num_reads;
  bool is_paired;
  std::string metadata;

  lib_info_file >> total_bases >> num_reads;
  std::getline(lib_info_file, metadata);  // eliminate the "\n"

  while (std::getline(lib_info_file, metadata)) {
    int64_t start, end;
    int max_read_len;
    lib_info_file >> start >> end >> max_read_len >> is_paired;
    libs_.emplace_back(pkg, start, end, max_read_len, is_paired, metadata);
    std::getline(lib_info_file, metadata);  // eliminate the "\n"
  }

  pkg->Clear();
  pkg->ReserveSequences(num_reads);
  pkg->ReserveBases(total_bases);
  BinaryReader reader(path_ + ".bin");

  xinfo("Before reading, sizeof seq_package: {}\n", pkg->size_in_byte());
  reader.ReadAll(pkg, reverse_seq);
  xinfo("After reading, sizeof seq_package: {}\n", pkg->size_in_byte());
}

std::pair<int64_t, int64_t> SequenceLibCollection::GetSize() const {
  std::ifstream lib_info_file(path_ + ".lib_info");
  int64_t total_bases, num_reads;
  lib_info_file >> total_bases >> num_reads;
  return {total_bases, num_reads};
}

namespace {

bool IsPlainFastqFile(const std::string &path) {
  struct stat st;
  if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size == 0) {
    return false;
  }
  FILE *fp = std::fopen(path.c_str(), "rb");
  if (!fp) return false;
  unsigned char hdr[2] = {0, 0};
  size_t n = std::fread(hdr, 1, 2, fp);
  std::fclose(fp);
  return n >= 1 && hdr[0] == '@';
}

inline void TrimNFast(const char *s, int len, int *bpos, int *epos) {
  *bpos = *epos = len;
  int i = 0;
  for (; i < len; ++i) {
    if (s[i] == 'N' || s[i] == 'n') {
      if (*bpos < len) break;
    } else if (*bpos == len) {
      *bpos = i;
    }
  }
  *epos = i;
}

bool ReadFastqSingleBatch(FILE *fp, size_t max_reads,
                          std::vector<std::string> &seqs, bool *eof_out) {
  seqs.clear();
  *eof_out = false;
  char line[16384];
  std::string s;
  for (size_t i = 0; i < max_reads; ++i) {
    if (!std::fgets(line, sizeof(line), fp)) {
      *eof_out = true;
      return true;
    }
    if (line[0] != '@') return false;
    size_t l = std::strlen(line);
    while (l == sizeof(line) - 1 && line[l - 1] != '\n') {
      if (!std::fgets(line, sizeof(line), fp)) return false;
      l = std::strlen(line);
    }
    s.clear();
    while (true) {
      if (!std::fgets(line, sizeof(line), fp)) return false;
      l = std::strlen(line);
      bool has_nl = (l > 0 && line[l - 1] == '\n');
      while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) --l;
      s.append(line, l);
      if (has_nl) break;
    }
    if (!std::fgets(line, sizeof(line), fp)) return false;
    if (line[0] != '+') return false;
    l = std::strlen(line);
    while (l == sizeof(line) - 1 && line[l - 1] != '\n') {
      if (!std::fgets(line, sizeof(line), fp)) return false;
      l = std::strlen(line);
    }
    while (true) {
      if (!std::fgets(line, sizeof(line), fp)) break;
      l = std::strlen(line);
      if (l == 0 || line[l - 1] == '\n') break;
    }
    seqs.push_back(std::move(s));
  }
  return true;
}

bool ReadFastqChunkPairs(FILE *fp1, FILE *fp2, size_t max_pairs,
                         std::vector<std::string> &seqs1,
                         std::vector<std::string> &seqs2, bool *eof_out) {
  bool ok1 = false, ok2 = false;
  bool eof1 = false, eof2 = false;
#pragma omp parallel sections num_threads(2)
  {
#pragma omp section
    { ok1 = ReadFastqSingleBatch(fp1, max_pairs, seqs1, &eof1); }
#pragma omp section
    { ok2 = ReadFastqSingleBatch(fp2, max_pairs, seqs2, &eof2); }
  }
  if (!ok1 || !ok2 || seqs1.size() != seqs2.size()) return false;
  *eof_out = (eof1 && eof2);
  return true;
}

}  // namespace

void SequenceLibCollection::LoadFromConfig(const std::string &lib_file,
                                           SeqPackage *pkg,
                                           bool write_bin_file,
                                           const std::string &out_prefix,
                                           int n_threads) {
  std::ifstream lib_config(lib_file);
  if (!lib_config.is_open()) {
    xfatal("File to open read_lib file: {}\n", lib_file.c_str());
  }

  std::unique_ptr<std::ofstream> bin_file;
  if (write_bin_file) {
    bin_file.reset(new std::ofstream(out_prefix + ".bin",
                                     std::ofstream::binary | std::ofstream::out));
  }

  pkg->Clear();
  libs_.clear();
  path_ = out_prefix;

  std::string metadata;
  std::string type;
  std::string file_name1;
  std::string file_name2;

  int64_t total_reads = 0;
  int64_t total_bases = 0;

  while (std::getline(lib_config, metadata)) {
    lib_config >> type;
    if (type == "pe") {
      lib_config >> file_name1 >> file_name2;
    } else if (type == "se" || type == "interleaved") {
      lib_config >> file_name1;
    } else {
      xerr("Cannot identify read library type {}\n", type.c_str());
      xfatal("Valid types: pe, se, interleaved\n");
    }

    int64_t begin_index = total_reads;
    unsigned max_read_len = 0;

    // Streaming fast path for uncompressed plain paired-end FASTQ (bounded ~16 MiB I/O RAM!)
    if (type == "pe" && !write_bin_file && IsPlainFastqFile(file_name1) &&
        IsPlainFastqFile(file_name2)) {
      FILE *fp1 = std::fopen(file_name1.c_str(), "rb");
      FILE *fp2 = std::fopen(file_name2.c_str(), "rb");
      if (fp1 && fp2) {
        static constexpr size_t kIoBuf = 1 << 20;
        std::vector<char> iobuf1(kIoBuf), iobuf2(kIoBuf);
        std::setvbuf(fp1, iobuf1.data(), _IOFBF, kIoBuf);
        std::setvbuf(fp2, iobuf2.data(), _IOFBF, kIoBuf);

        struct stat st1, st2;
        if (stat(file_name1.c_str(), &st1) == 0 &&
            stat(file_name2.c_str(), &st2) == 0) {
          size_t est_bases = static_cast<size_t>(st1.st_size + st2.st_size) / 2;
          pkg->ReserveBases(pkg->base_count() + est_bases);
        }

        const size_t kBatchPairs = 65536;
        std::vector<std::string> seqs1, seqs2;
        seqs1.reserve(kBatchPairs);
        seqs2.reserve(kBatchPairs);
        bool eof = false;
        bool ok = true;
        int nt = std::max(1, std::min(n_threads, 8));
        std::vector<SeqPackage> chunks(nt);
        std::vector<unsigned> chunk_max(nt, 0);
        std::vector<SeqPackage::TWord> tmp_seq;

        while (!eof) {
          if (!ReadFastqChunkPairs(fp1, fp2, kBatchPairs, seqs1, seqs2, &eof)) {
            ok = false;
            break;
          }
          size_t np = seqs1.size();
          if (np == 0) break;
          if (np >= 4096 && nt > 1) {
#pragma omp parallel num_threads(nt)
            {
              int tid = omp_get_thread_num();
              size_t pb = (np * tid) / nt;
              size_t pe = (np * (tid + 1)) / nt;
              chunks[tid].Clear();
              unsigned cm = 0;
              for (size_t i = pb; i < pe; ++i) {
                int b1, e1, b2, e2;
                TrimNFast(seqs1[i].data(), static_cast<int>(seqs1[i].size()),
                          &b1, &e1);
                TrimNFast(seqs2[i].data(), static_cast<int>(seqs2[i].size()),
                          &b2, &e2);
                unsigned l1 = static_cast<unsigned>(e1 - b1);
                unsigned l2 = static_cast<unsigned>(e2 - b2);
                chunks[tid].AppendStringSequence(seqs1[i].data() + b1, l1);
                chunks[tid].AppendStringSequence(seqs2[i].data() + b2, l2);
                if (l1 > cm) cm = l1;
                if (l2 > cm) cm = l2;
              }
              chunk_max[tid] = cm;
            }
            for (int tid = 0; tid < nt; ++tid) {
              if (chunk_max[tid] > max_read_len) max_read_len = chunk_max[tid];
              size_t cn = chunks[tid].seq_count();
              for (size_t j = 0; j < cn; ++j) {
                tmp_seq.clear();
                chunks[tid].FetchSequence(j, &tmp_seq);
                pkg->AppendCompactSequence(tmp_seq.data(),
                                           chunks[tid].seq_length(j));
              }
            }
          } else {
            for (size_t i = 0; i < np; ++i) {
              int b1, e1, b2, e2;
              TrimNFast(seqs1[i].data(), static_cast<int>(seqs1[i].size()), &b1,
                        &e1);
              TrimNFast(seqs2[i].data(), static_cast<int>(seqs2[i].size()), &b2,
                        &e2);
              unsigned l1 = static_cast<unsigned>(e1 - b1);
              unsigned l2 = static_cast<unsigned>(e2 - b2);
              pkg->AppendStringSequence(seqs1[i].data() + b1, l1);
              pkg->AppendStringSequence(seqs2[i].data() + b2, l2);
              if (l1 > max_read_len) max_read_len = l1;
              if (l2 > max_read_len) max_read_len = l2;
            }
          }
        }
        std::fclose(fp1);
        std::fclose(fp2);
        if (ok) {
          total_reads = static_cast<int64_t>(pkg->seq_count());
          total_bases = static_cast<int64_t>(pkg->base_count());
          if (max_read_len == 0 && total_reads > begin_index) max_read_len = 1;
          xinfo("Lib {} ({s}): {s}, {} reads, {} max length\n", libs_.size(),
                metadata.c_str(), type.c_str(), total_reads - begin_index,
                max_read_len);
          libs_.emplace_back(pkg, begin_index, total_reads, max_read_len, true,
                             metadata);
          std::getline(lib_config, metadata);
          continue;
        }
        // If fast path saw malformed/non-standard FASTQ, reset and use kseq.
        pkg->Clear();
        libs_.clear();
        total_reads = 0;
        total_bases = 0;
        begin_index = 0;
        max_read_len = 0;
      } else {
        if (fp1) std::fclose(fp1);
        if (fp2) std::fclose(fp2);
      }
    }

    // Standard streaming path (handles .gz, .bz2, FIFOs, FASTA, SE, interleaved)
    std::unique_ptr<BaseSequenceReader> reader;
    if (type == "pe") {
      reader.reset(new PairedFastxReader(file_name1, file_name2));
    } else {
      reader.reset(new FastxReader(file_name1));
    }
    AsyncSequenceReader async_reader(reader.get());
    std::vector<SeqPackage::TWord> tmp_seq;
    while (true) {
      const auto &seq_batch = async_reader.Next();
      if (seq_batch.seq_count() == 0) break;
      if (write_bin_file) {
        seq_batch.WriteSequences(*bin_file);
      }
      size_t bn = seq_batch.seq_count();
      for (size_t j = 0; j < bn; ++j) {
        tmp_seq.clear();
        seq_batch.FetchSequence(j, &tmp_seq);
        pkg->AppendCompactSequence(tmp_seq.data(), seq_batch.seq_length(j));
      }
      max_read_len = std::max(max_read_len, seq_batch.max_length());
    }
    total_reads = static_cast<int64_t>(pkg->seq_count());
    total_bases = static_cast<int64_t>(pkg->base_count());

    if ((type == "pe" || type == "interleaved") &&
        (total_reads - begin_index) % 2 != 0) {
      xerr("PE library number of reads is odd: {}!\n",
           total_reads - begin_index);
      xfatal("File(s): {s}\n", metadata.c_str());
    }

    xinfo("Lib {} ({s}): {s}, {} reads, {} max length\n", libs_.size(),
          metadata.c_str(), type.c_str(), total_reads - begin_index,
          max_read_len);
    libs_.emplace_back(pkg, begin_index, total_reads, max_read_len,
                       type != "se", metadata);
    std::getline(lib_config, metadata);  // eliminate the "\n"
  }

  pkg->BuildIndex();

  std::ofstream lib_info_file(out_prefix + ".lib_info");
  lib_info_file << total_bases << ' ' << total_reads << '\n';
  for (auto &lib : libs_) {
    lib.DumpMetadata(lib_info_file);
  }
  lib_info_file.close();
}
