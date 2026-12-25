/**
 * @file sequence.cpp
 * @brief
 * @author Yu Peng (ypeng@cs.hku.hk)
 * @version 1.0.0
 * @date 2011-08-02
 */

#include "idba/sequence.h"

#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>

#include "idba/kmer.h"

using namespace std;

istream &operator>>(istream &is, Sequence &seq) {
  getline(is, seq.bases_);
  if (!is) return is;

  string line;
  while (is && (isalnum(is.peek()) || is.peek() == '\n') && getline(is, line))
    seq.bases_ += line;
  is.clear();

  seq.Encode();

  return is;
}

ostream &operator<<(ostream &os, const Sequence &seq) {
  Sequence tmp = seq;
  tmp.Decode();
  return os << tmp.bases_;
}

const Sequence &Sequence::Assign(const IdbaKmer &kmer) {
  bases_.resize(kmer.size());
  for (unsigned i = 0; i < bases_.size(); ++i) bases_[i] = kmer[i];
  return *this;
}

const Sequence &Sequence::ReverseComplement() {
  reverse(bases_.begin(), bases_.end());
  for (unsigned i = 0; i < bases_.size(); ++i) {
    switch (bases_[i]) {
      case 'a':
      case 'A':
        bases_[i] = 'T';
        break;

      case 'c':
      case 'C':
        bases_[i] = 'G';
        break;

      case 'g':
      case 'G':
        bases_[i] = 'C';
        break;

      case 't':
      case 'T':
        bases_[i] = 'A';
        break;

      case 0:
      case 1:
      case 2:
      case 3:
        bases_[i] = 3 - bases_[i];
        break;

      case 'N':
      case 4:
        break;

      default:
        throw logic_error("reverse complement error: unkown character.");
    }
  }

  return *this;
}

bool Sequence::IsValid() const {
  for (unsigned i = 0; i < bases_.size(); ++i) {
    if (!IsValid(bases_[i])) return false;
  }
  return true;
}

bool Sequence::IsPalindrome() const {
  if (bases_.size() & 1u) return false;
  unsigned half = bases_.size() >> 1;
  for (unsigned i = 0; i < half; ++i) {
    if (bases_[i] + bases_[bases_.size() - 1 - i] != 3) return false;
  }
  return true;
}

IdbaKmer Sequence::GetIdbaKmer(uint32_t offset, uint32_t kmer_size) const {
  IdbaKmer kmer(kmer_size);
  uint64_t *dst = kmer.raw_data();
  const char *p = bases_.data() + offset;
  uint32_t full_words = kmer_size >> 5;
  for (uint32_t w = 0; w < full_words; ++w) {
    uint64_t v = 0;
    const char *wp = p + (w << 5);
    for (int j = 31; j >= 0; --j) {
      v = (v << 2) | (static_cast<uint8_t>(wp[j]) & 3u);
    }
    dst[w] = v;
  }
  uint32_t rem = kmer_size & 31u;
  if (rem > 0) {
    uint64_t v = 0;
    const char *wp = p + (full_words << 5);
    for (int j = static_cast<int>(rem) - 1; j >= 0; --j) {
      v = (v << 2) | (static_cast<uint8_t>(wp[j]) & 3u);
    }
    dst[full_words] = v;
  }
  return kmer;
}

void Sequence::Encode() {
  for (unsigned i = 0; i < bases_.size(); ++i) {
    switch (bases_[i]) {
      case 'a':
      case 'A':
        bases_[i] = 0;
        break;

      case 'c':
      case 'C':
        bases_[i] = 1;
        break;

      case 'g':
      case 'G':
        bases_[i] = 2;
        break;

      case 't':
      case 'T':
        bases_[i] = 3;
        break;

      case 'n':
      case 'N':
        bases_[i] = 4;
        break;

      default:
        bases_[i] = 4;
        break;
        // throw logic_error("encode error: unkown character.");
    }
  }
}

void Sequence::Decode() {
  for (unsigned i = 0; i < bases_.size(); ++i) {
    switch (bases_[i]) {
      case 0:
        bases_[i] = 'A';
        break;

      case 1:
        bases_[i] = 'C';
        break;

      case 2:
        bases_[i] = 'G';
        break;

      case 3:
        bases_[i] = 'T';
        break;

      case 4:
        bases_[i] = 'N';
        break;

      default:
        throw logic_error("decode error: unkown character.");
    }
  }
}

ostream &WriteFasta(ostream &os, const Sequence &seq, const string &comment) {
  return os << ">" << comment << "\n" << seq << "\n";
}
