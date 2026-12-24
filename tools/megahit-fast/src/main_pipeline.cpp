/*
 *  MEGAHIT-fast Unified In-Process Pipeline Driver
 *  Copyright (C) 2026 fastbio contributors (derived from MEGAHIT v1.2.9)
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <dirent.h>
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "definitions.h"
#include "localasm/local_assemble.h"
#include "sequence/io/kseq.h"
#include "sequence/io/sequence_lib.h"
#include "sorting/kmer_counter.h"
#include "sorting/seq_to_sdbg.h"
#include "utils/cuda_loader.h"
#include "utils/histgram.h"
#include "utils/options_description.h"
#include "utils/utils.h"

#ifndef KSEQ_INITED
#define KSEQ_INITED
KSEQ_INIT(gzFile, gzread)
#endif

int main_assemble(int argc, char **argv);
int RunIterateInMemory(const std::string &contig_file,
                       const std::string &bubble_file,
                       const SeqPackage &read_pkg, int num_cpu_threads,
                       int kmer_k, int step, const std::string &output_prefix,
                       const megahit_cuda::CudaApi *cuda,
                       megahit_cuda::DeviceMode dev_mode,
                       bool gpu_reads_resident);

namespace {

struct PipelineOption {
  std::string read_lib_file;
  std::string tmp_dir;
  std::string contig_dir;
  std::string final_contigs;
  std::string k_list_str{"21,29,39,59,79,99,119,141"};
  bool auto_k{false};
  int min_count{2};
  double host_mem{0};
  int mem_flag{1};
  int num_cpu_threads{0};
  int min_contig_len{200};
  int max_tip_len{-1};
  int prune_level{2};
  double prune_depth{2.0};
  int bubble_level{2};
  int merge_len{20};
  double merge_similar{0.95};
  double disconnect_ratio{0.1};
  double low_local_ratio{0.2};
  int cleaning_rounds{5};
  bool no_mercy{false};
  bool no_local{false};
  bool keep_tmp_files{false};
  std::string device{"cpu"};
};

bool FileExists(const std::string &path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0;
}

int64_t FileSize(const std::string &path) {
  struct stat st;
  if (stat(path.c_str(), &st) != 0) return 0;
  return static_cast<int64_t>(st.st_size);
}

void RemoveIfExists(const std::string &path) {
  if (FileExists(path)) {
    std::remove(path.c_str());
  }
}

void MkdirIfNotExists(const std::string &path) {
  if (!FileExists(path)) {
    mkdir(path.c_str(), 0775);
  }
}

std::string GraphPrefix(const std::string &tmp_dir, int k) {
  std::string dir = tmp_dir + "/k" + std::to_string(k);
  MkdirIfNotExists(dir);
  return dir + "/" + std::to_string(k);
}

std::string ContigPrefix(const std::string &contig_dir, int k) {
  return contig_dir + "/k" + std::to_string(k);
}

void RemoveTempAfterBuild(const std::string &tmp_dir, int k, int n_threads) {
  std::string pref = GraphPrefix(tmp_dir, k);
  for (int i = 0; i < n_threads; ++i) {
    RemoveIfExists(pref + ".edges." + std::to_string(i));
    RemoveIfExists(pref + ".mercy." + std::to_string(i));
  }
  for (int i = 0; i < 64; ++i) {
    RemoveIfExists(pref + ".mercy_cand." + std::to_string(i));
  }
  RemoveIfExists(pref + ".cand");
}

void RemoveTempAfterAssemble(const std::string &tmp_dir, int k, int n_threads) {
  std::string pref = GraphPrefix(tmp_dir, k);
  const char *exts[] = {"w", "last", "isd", "dn", "f", "mul", "mul2"};
  for (const char *ext : exts) {
    RemoveIfExists(pref + "." + ext);
  }
  for (int i = 0; i < n_threads; ++i) {
    RemoveIfExists(pref + ".sdbg." + std::to_string(i));
  }
}

std::vector<int> ParseKList(const std::string &s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) out.push_back(std::stoi(tok));
  }
  return out;
}

void RunAssembleInProcess(const PipelineOption &p, int cur_k, int k_max) {
  int min_standalone =
      std::max(std::min(k_max * 3 - 1, static_cast<int>(p.min_contig_len * 1.5)),
               p.min_contig_len);
  if (p.max_tip_len >= 0) {
    min_standalone = std::max(p.max_tip_len + k_max - 1, p.min_contig_len);
  }

  std::vector<std::string> args;
  args.push_back("assemble");
  args.push_back("-s");
  args.push_back(GraphPrefix(p.tmp_dir, cur_k));
  args.push_back("-o");
  args.push_back(ContigPrefix(p.contig_dir, cur_k));
  args.push_back("-t");
  args.push_back(std::to_string(p.num_cpu_threads));
  args.push_back("--min_standalone");
  args.push_back(std::to_string(min_standalone));
  args.push_back("--prune_level");
  args.push_back(std::to_string(p.prune_level));
  args.push_back("--merge_len");
  args.push_back(std::to_string(p.merge_len));
  args.push_back("--merge_similar");
  args.push_back(std::to_string(p.merge_similar));
  args.push_back("--cleaning_rounds");
  args.push_back(std::to_string(p.cleaning_rounds));
  args.push_back("--disconnect_ratio");
  args.push_back(std::to_string(p.disconnect_ratio));
  args.push_back("--low_local_ratio");
  args.push_back(std::to_string(p.low_local_ratio));
  args.push_back("--min_depth");
  args.push_back(std::to_string(p.prune_depth));
  args.push_back("--bubble_level");
  args.push_back(std::to_string(p.bubble_level));

  args.push_back("--max_tip_len");
  if (p.max_tip_len == -1 && cur_k * 3 - 1 > p.min_contig_len * 1.5) {
    args.push_back(std::to_string(
        std::max(1, static_cast<int>(p.min_contig_len * 1.5) + 1 - cur_k)));
  } else {
    args.push_back(std::to_string(p.max_tip_len));
  }

  if (cur_k < k_max) args.push_back("--careful_bubble");
  if (cur_k == k_max) args.push_back("--is_final_round");
  if (p.no_local) args.push_back("--output_standalone");

  std::vector<char *> argv;
  argv.reserve(args.size() + 1);
  for (auto &a : args) argv.push_back(&a[0]);
  argv.push_back(nullptr);

  int rc = main_assemble(static_cast<int>(args.size()), argv.data());
  if (rc != 0) {
    xfatal("assemble failed for k = {} (rc = {})\n", cur_k, rc);
  }
}

void MergeFinalContigs(const PipelineOption &p, int final_k) {
  std::vector<std::string> inputs;
  DIR *dp = opendir(p.contig_dir.c_str());
  if (dp) {
    const std::string suffix = ".final.contigs.fa";
    struct dirent *ent;
    while ((ent = readdir(dp)) != nullptr) {
      std::string name(ent->d_name);
      if (name.size() > suffix.size() &&
          name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        inputs.push_back(p.contig_dir + "/" + name);
      }
    }
    closedir(dp);
  }
  std::sort(inputs.begin(), inputs.end());
  std::string final_k_fa = ContigPrefix(p.contig_dir, final_k) + ".contigs.fa";
  if (FileExists(final_k_fa)) {
    inputs.push_back(final_k_fa);
  }

  FILE *out_fp = std::fopen(p.final_contigs.c_str(), "wb");
  if (!out_fp) {
    xfatal("Cannot open final contigs output file: {s}\n",
           p.final_contigs.c_str());
  }

  Histgram<long long, NullMutex> hist;
  const unsigned min_len = static_cast<unsigned>(p.min_contig_len);
  for (const auto &path : inputs) {
    gzFile fp = gzopen(path.c_str(), "r");
    if (!fp) continue;
    kseq_t *seq = kseq_init(fp);
    while (kseq_read(seq) >= 0) {
      if (seq->seq.l >= min_len) {
        hist.insert(seq->seq.l);
        if (seq->comment.l > 0) {
          std::fprintf(out_fp, ">%s %s\n%s\n", seq->name.s, seq->comment.s,
                       seq->seq.s);
        } else {
          std::fprintf(out_fp, ">%s \n%s\n", seq->name.s, seq->seq.s);
        }
      }
    }
    kseq_destroy(seq);
    gzclose(fp);
  }
  std::fclose(out_fp);

  long long total_bases = hist.sum();
  std::fprintf(stderr,
               "[PIPE] %d contigs, total %lld bp, min %lld bp, max %lld bp, "
               "avg %d bp, N50 %lld bp\n",
               static_cast<int>(hist.size()), total_bases, hist.minimum(),
               hist.maximum(), static_cast<int>(hist.mean() + 0.5),
               hist.Nx(total_bases * 0.5));
}

}  // namespace

int main_pipeline(int argc, char **argv) {
  AutoMaxRssRecorder recorder;
  PipelineOption p;

  OptionsDescription desc;
  desc.AddOption("read_lib_file", "", p.read_lib_file, "read library file");
  desc.AddOption("tmp_dir", "", p.tmp_dir, "temp directory");
  desc.AddOption("contig_dir", "", p.contig_dir, "intermediate contigs dir");
  desc.AddOption("final_contigs", "", p.final_contigs, "final contigs output");
  desc.AddOption("k_list", "", p.k_list_str, "comma-separated k list");
  desc.AddOption("auto_k", "", p.auto_k, "auto adjust k_max by read length");
  desc.AddOption("min_count", "", p.min_count, "min multiplicity");
  desc.AddOption("host_mem", "", p.host_mem, "host memory limit in bytes");
  desc.AddOption("mem_flag", "", p.mem_flag, "memory mode flag");
  desc.AddOption("num_cpu_threads", "t", p.num_cpu_threads, "CPU threads");
  desc.AddOption("min_contig_len", "", p.min_contig_len, "min contig len");
  desc.AddOption("max_tip_len", "", p.max_tip_len, "max tip len");
  desc.AddOption("prune_level", "", p.prune_level, "prune level");
  desc.AddOption("prune_depth", "", p.prune_depth, "prune depth");
  desc.AddOption("bubble_level", "", p.bubble_level, "bubble level");
  desc.AddOption("merge_len", "", p.merge_len, "merge len");
  desc.AddOption("merge_similar", "", p.merge_similar, "merge similarity");
  desc.AddOption("disconnect_ratio", "", p.disconnect_ratio, "disconnect ratio");
  desc.AddOption("low_local_ratio", "", p.low_local_ratio, "low local ratio");
  desc.AddOption("cleaning_rounds", "", p.cleaning_rounds, "cleaning rounds");
  desc.AddOption("no_mercy", "", p.no_mercy, "disable mercy edges");
  desc.AddOption("no_local", "", p.no_local, "disable local assembly");
  desc.AddOption("keep_tmp_files", "", p.keep_tmp_files, "keep tmp files");
  desc.AddOption("device", "", p.device, "execution device: cpu, gpu, or auto");

  try {
    desc.Parse(argc, argv);
    if (p.read_lib_file.empty() || p.tmp_dir.empty() || p.contig_dir.empty() ||
        p.final_contigs.empty()) {
      throw std::logic_error("Missing required pipeline arguments");
    }
    if (p.num_cpu_threads <= 0) {
      p.num_cpu_threads = omp_get_max_threads();
    }
  } catch (std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }

  omp_set_num_threads(p.num_cpu_threads);

  // Single process-wide CUDA acquisition (0 dlopen in --device cpu!).
  megahit_cuda::DeviceMode dev_mode = megahit_cuda::ParseDeviceMode(p.device);
  const megahit_cuda::CudaApi *cuda =
      megahit_cuda::AcquireCuda(dev_mode, "pipeline");
  if (cuda != nullptr) {
    std::fprintf(stderr,
                 "[PIPE] CUDA acceleration enabled (--device %s): %s (sm_%d%d, %s)\n",
                 p.device.c_str(), cuda->device_name.c_str(), cuda->cc_major,
                 cuda->cc_minor, cuda->lib_path.c_str());
  } else {
    p.device = "cpu";
    dev_mode = megahit_cuda::DeviceMode::kCpu;
  }

  // Step 1: Load reads ONCE into memory (parallel FASTQ fast path for plain PE)
  SimpleTimer stage_timer;
  stage_timer.reset();
  stage_timer.start();
  SequenceLibCollection lib_collection;
  SeqPackage read_pkg;
  lib_collection.LoadFromConfig(p.read_lib_file, &read_pkg, p.keep_tmp_files,
                                p.read_lib_file, p.num_cpu_threads);
  stage_timer.stop();
  xinfo("[STAGE] buildlib_inmem done. Time elapsed: {.4}\n",
        stage_timer.elapsed());

  std::vector<int> k_list = ParseKList(p.k_list_str);
  if (k_list.empty()) {
    xfatal("Empty k_list\n");
  }
  if (p.auto_k && k_list.size() > 1) {
    unsigned max_read_len = read_pkg.max_length();
    std::vector<int> filtered;
    for (int k : k_list) {
      if (k < static_cast<int>(max_read_len) + 20) filtered.push_back(k);
    }
    if (!filtered.empty()) {
      k_list.swap(filtered);
      std::fprintf(stderr, "[PIPE] k-max reset to: %d\n", k_list.back());
    }
  }
  const int k_min = k_list.front();
  const int k_max = k_list.back();

  // Step 2: Count solid (k_min+1)-mers directly on reversed in-memory read_pkg
  {
    stage_timer.reset();
    stage_timer.start();
    read_pkg.ReverseAllSequencesInPlace(p.num_cpu_threads);
    KmerCounterOption kc_opt;
    kc_opt.k = static_cast<unsigned>(k_min);
    kc_opt.solid_threshold = p.min_count;
    kc_opt.host_mem = p.host_mem;
    kc_opt.n_threads = p.num_cpu_threads;
    kc_opt.read_lib_file = p.read_lib_file;
    kc_opt.output_prefix = GraphPrefix(p.tmp_dir, k_min);
    kc_opt.mem_flag = p.mem_flag;
    kc_opt.device = p.device;

    KmerCounter counter(kc_opt);
    counter.SetExternalSeqPackage(&read_pkg);
    counter.RunSmart();
    read_pkg.ReverseAllSequencesInPlace(p.num_cpu_threads);
    stage_timer.stop();
    xinfo("[STAGE] count(k={}) done. Time elapsed: {.4}\n", k_min,
          stage_timer.elapsed());
  }

  // Upload forward read_pkg ONCE to GPU VRAM for all local & iterate rounds
  bool gpu_reads_resident = false;
  if (cuda != nullptr && cuda->set_reads != nullptr &&
      read_pkg.seq_count() > 0 && k_list.size() > 1) {
    const uint64_t nr = read_pkg.seq_count();
    const uint32_t flen =
        read_pkg.is_fixed_length() ? read_pkg.fixed_length() : 0u;
    std::vector<uint64_t> starts;
    std::vector<uint32_t> lens;
    const uint64_t *s_ptr = nullptr;
    const uint32_t *l_ptr = nullptr;
    if (flen == 0u) {
      starts.resize(nr);
      lens.resize(nr);
#pragma omp parallel for schedule(static)
      for (uint64_t i = 0; i < nr; ++i) {
        starts[i] = read_pkg.seq_start_pos(i);
        lens[i] = read_pkg.seq_length(i);
      }
      s_ptr = starts.data();
      l_ptr = lens.data();
    }
    char err_buf[512] = {0};
    MegahitGpuStats up_st = {0, 0, 0, 0, 0};
    int rc = cuda->set_reads(read_pkg.raw_words(), read_pkg.word_count(), 0ULL,
                             flen, s_ptr, l_ptr, nr, &up_st, err_buf,
                             sizeof(err_buf));
    if (rc == 0) {
      gpu_reads_resident = true;
      megahit_cuda::LogGpuStats("pipeline:upload_reads", up_st);
    } else if (rc < 0 && dev_mode == megahit_cuda::DeviceMode::kGpu) {
      xfatal("GPU set_reads failed in --device gpu mode: {s}\n",
             err_buf[0] ? err_buf : "set_reads error");
    } else {
      xwarn("Resident GPU reads disabled (falling back to chunked): {s}\n",
            err_buf[0] ? err_buf : "VRAM budget");
    }
  }

  // Helper to run seq2sdbg for (kmer_k, kmer_from)
  auto run_build_graph = [&](int kmer_k, int kmer_from) -> bool {
    Seq2SdbgOption s_opt;
    s_opt.host_mem = p.host_mem;
    s_opt.mem_flag = p.mem_flag;
    s_opt.output_prefix = GraphPrefix(p.tmp_dir, kmer_k);
    s_opt.n_threads = p.num_cpu_threads;
    s_opt.k = static_cast<unsigned>(kmer_k);
    s_opt.k_from = static_cast<unsigned>(kmer_from);

    int64_t file_size = 0;
    std::string gpref = GraphPrefix(p.tmp_dir, kmer_k);
    if (FileExists(gpref + ".edges.0")) {
      s_opt.input_prefix = gpref;
      file_size += FileSize(gpref + ".edges.0");
      int tid = 1;
      while (FileExists(gpref + ".edges." + std::to_string(tid))) {
        file_size += FileSize(gpref + ".edges." + std::to_string(tid));
        ++tid;
      }
    }

    if (kmer_from > 0) {
      std::string cpref = ContigPrefix(p.contig_dir, kmer_from);
      if (FileExists(cpref + ".addi.fa")) {
        s_opt.addi_contig = cpref + ".addi.fa";
        file_size += FileSize(s_opt.addi_contig);
      }
      if (FileExists(cpref + ".local.fa")) {
        s_opt.local_contig = cpref + ".local.fa";
        file_size += FileSize(s_opt.local_contig);
      }
      if (FileExists(cpref + ".contigs.fa")) {
        s_opt.contig = cpref + ".contigs.fa";
        s_opt.bubble_seq = cpref + ".bubble_seq.fa";
      }
      if (file_size == 0) {
        return false;  // EarlyTerminate
      }
    }
    if (!p.no_mercy && kmer_k == k_min) {
      s_opt.need_mercy = true;
    }

    stage_timer.reset();
    stage_timer.start();
    SeqToSdbg builder(s_opt);
    builder.Run();
    if (!p.keep_tmp_files) {
      RemoveTempAfterBuild(p.tmp_dir, kmer_k, p.num_cpu_threads);
    }
    stage_timer.stop();
    xinfo("[STAGE] seq2sdbg(k={}) done. Time elapsed: {.4}\n", kmer_k,
          stage_timer.elapsed());
    return true;
  };

  // Step 3: Build + Assemble first graph (k_min)
  run_build_graph(k_min, 0);
  stage_timer.reset();
  stage_timer.start();
  RunAssembleInProcess(p, k_min, k_max);
  if (!p.keep_tmp_files && k_min != k_max) {
    RemoveTempAfterAssemble(p.tmp_dir, k_min, p.num_cpu_threads);
  }
  stage_timer.stop();
  xinfo("[STAGE] assemble(k={}) done. Time elapsed: {.4}\n", k_min,
        stage_timer.elapsed());

  // Step 4: Iterative multi-k loop
  int final_k = k_max;
  for (size_t idx = 0; idx + 1 < k_list.size(); ++idx) {
    int cur_k = k_list[idx];
    int next_k = k_list[idx + 1];
    int step = next_k - cur_k;

    if (!p.no_local) {
      stage_timer.reset();
      stage_timer.start();
      LocalAsmOption la_opt;
      la_opt.contig_file = ContigPrefix(p.contig_dir, cur_k) + ".contigs.fa";
      la_opt.lib_file_prefix = p.read_lib_file;
      la_opt.num_threads = static_cast<uint32_t>(p.num_cpu_threads);
      la_opt.output_file = ContigPrefix(p.contig_dir, cur_k) + ".local.fa";
      la_opt.kmax = static_cast<uint32_t>(next_k);
      la_opt.device = p.device;
      RunLocalAssemblyInMemory(la_opt, read_pkg, lib_collection, cuda,
                               gpu_reads_resident);
      stage_timer.stop();
      xinfo("[STAGE] local(k={}) done. Time elapsed: {.4}\n", cur_k,
            stage_timer.elapsed());
    }

    stage_timer.reset();
    stage_timer.start();
    RunIterateInMemory(ContigPrefix(p.contig_dir, cur_k) + ".contigs.fa",
                       ContigPrefix(p.contig_dir, cur_k) + ".bubble_seq.fa",
                       read_pkg, p.num_cpu_threads, cur_k, step,
                       GraphPrefix(p.tmp_dir, next_k), cuda, dev_mode,
                       gpu_reads_resident);
    stage_timer.stop();
    xinfo("[STAGE] iterate({}->{}) done. Time elapsed: {.4}\n", cur_k, next_k,
          stage_timer.elapsed());

    if (!run_build_graph(next_k, cur_k)) {
      final_k = cur_k;
      break;
    }

    stage_timer.reset();
    stage_timer.start();
    RunAssembleInProcess(p, next_k, k_max);
    if (!p.keep_tmp_files && next_k != k_max) {
      RemoveTempAfterAssemble(p.tmp_dir, next_k, p.num_cpu_threads);
    }
    stage_timer.stop();
    xinfo("[STAGE] assemble(k={}) done. Time elapsed: {.4}\n", next_k,
          stage_timer.elapsed());
  }

  if (gpu_reads_resident && cuda != nullptr && cuda->clear_reads != nullptr) {
    cuda->clear_reads();
  }

  // Step 5: Merge final contigs
  MergeFinalContigs(p, final_k);
  return 0;
}
