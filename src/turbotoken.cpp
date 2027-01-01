// TurboToken: byte-level BPE trainer and encoder exposed to Python.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;
using Id = std::uint32_t;
using Pair = std::pair<Id, Id>;

namespace {

std::uint64_t key(Id a, Id b) { return (std::uint64_t{a} << 32) | b; }

bool is_space(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

// A chunk is a run of whitespace followed by a run of non-whitespace.
// Merges never cross chunk boundaries.
std::vector<std::string_view> split(std::string_view text) {
    std::vector<std::string_view> chunks;
    std::size_t start = 0;
    for (std::size_t i = 1; i < text.size(); ++i) {
        if (is_space(text[i]) && !is_space(text[i - 1])) {
            chunks.push_back(text.substr(start, i - start));
            start = i;
        }
    }
    if (start < text.size()) chunks.push_back(text.substr(start));
    return chunks;
}

class Tokenizer {
public:
    explicit Tokenizer(const std::vector<Pair>& merges = {}) {
        for (int b = 0; b < 256; ++b) vocab_.emplace_back(1, static_cast<char>(b));
        for (const auto& [a, b] : merges) add_merge(a, b);
    }

    static Tokenizer train(const std::string& text, std::size_t vocab_size) {
        if (vocab_size < 256) throw std::invalid_argument("vocab_size must be at least 256");
        std::map<std::string_view, std::size_t> counts;
        for (auto chunk : split(text)) ++counts[chunk];

        std::vector<std::pair<std::vector<Id>, std::size_t>> words;
        for (const auto& [chunk, n] : counts) {
            std::vector<Id> ids;
            for (unsigned char c : chunk) ids.push_back(c);
            words.emplace_back(std::move(ids), n);
        }

        Tokenizer tok;
        while (tok.vocab_.size() < vocab_size) {
            std::map<Pair, std::size_t> pairs;
            for (const auto& [ids, n] : words)
                for (std::size_t i = 1; i < ids.size(); ++i) pairs[{ids[i - 1], ids[i]}] += n;

            // Ordered map plus a strict comparison: ties go to the smallest pair.
            Pair best{};
            std::size_t best_count = 1;
            for (const auto& [pair, n] : pairs)
                if (n > best_count) { best = pair; best_count = n; }
            if (best_count < 2) break;

            const Id merged = tok.add_merge(best.first, best.second);
            for (auto& [ids, n] : words) {
                std::size_t out = 0;
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    if (i + 1 < ids.size() && ids[i] == best.first && ids[i + 1] == best.second) {
                        ids[out++] = merged;
                        ++i;
                    } else {
                        ids[out++] = ids[i];
                    }
                }
                ids.resize(out);
            }
        }
        return tok;
    }

    std::vector<Id> encode(const std::string& text) const {
        std::vector<Id> out;
        for (auto chunk : split(text)) encode_chunk(chunk, out);
        return out;
    }

    std::vector<std::vector<Id>> encode_batch(const std::vector<std::string>& texts,
                                              unsigned threads) const {
        if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
        threads = static_cast<unsigned>(std::min<std::size_t>(threads, texts.size()));
        std::vector<std::vector<Id>> out(texts.size());
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                for (std::size_t i = t; i < texts.size(); i += threads) out[i] = encode(texts[i]);
            });
        for (auto& worker : pool) worker.join();
        return out;
    }

    std::string decode(const std::vector<Id>& ids) const {
        std::string out;
        for (Id id : ids) {
            if (id >= vocab_.size()) throw std::out_of_range("unknown token id " + std::to_string(id));
            out += vocab_[id];
        }
        return out;
    }

    const std::vector<Pair>& merges() const { return merges_; }
    std::size_t vocab_size() const { return vocab_.size(); }

private:
    Id add_merge(Id a, Id b) {
        if (a >= vocab_.size() || b >= vocab_.size())
            throw std::invalid_argument("merge refers to a token that does not exist yet");
        const Id id = static_cast<Id>(vocab_.size());
        if (!ranks_.emplace(key(a, b), id).second) throw std::invalid_argument("duplicate merge");
        vocab_.push_back(vocab_[a] + vocab_[b]);
        merges_.emplace_back(a, b);
        return id;
    }

    // Linked list of tokens plus a min-heap of candidate merges: O(n log n).
    void encode_chunk(std::string_view chunk, std::vector<Id>& out) const {
        struct Node { Id id; int prev, next; bool alive; };
        struct Candidate {
            Id merged; int left; Id a, b;
            bool operator>(const Candidate& o) const {
                return merged != o.merged ? merged > o.merged : left > o.left;
            }
        };
        const int n = static_cast<int>(chunk.size());
        std::vector<Node> nodes(n);
        for (int i = 0; i < n; ++i)
            nodes[i] = {static_cast<unsigned char>(chunk[i]), i - 1, i + 1 < n ? i + 1 : -1, true};

        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> heap;
        auto push = [&](int left) {
            if (left < 0 || nodes[left].next < 0) return;
            const Id a = nodes[left].id, b = nodes[nodes[left].next].id;
            if (auto it = ranks_.find(key(a, b)); it != ranks_.end())
                heap.push({it->second, left, a, b});
        };
        for (int i = 0; i + 1 < n; ++i) push(i);

        while (!heap.empty()) {
            const Candidate c = heap.top();
            heap.pop();
            Node& left = nodes[c.left];
            if (!left.alive || left.id != c.a || left.next < 0) continue;  // stale entry
            Node& right = nodes[left.next];
            if (right.id != c.b) continue;
            right.alive = false;
            left.id = c.merged;
            left.next = right.next;
            if (left.next >= 0) nodes[left.next].prev = c.left;
            push(left.prev);
            push(c.left);
        }
        for (int i = n ? 0 : -1; i >= 0; i = nodes[i].next) out.push_back(nodes[i].id);
    }

    std::vector<std::string> vocab_;
    std::vector<Pair> merges_;
    std::unordered_map<std::uint64_t, Id> ranks_;
};

}  // namespace

PYBIND11_MODULE(turbotoken, m) {
    m.doc() = "Byte-level BPE tokenizer written in C++";
    using release = py::call_guard<py::gil_scoped_release>;
    py::class_<Tokenizer>(m, "Tokenizer")
        .def(py::init<const std::vector<Pair>&>(), py::arg("merges") = std::vector<Pair>{})
        .def_static("train", &Tokenizer::train, py::arg("text"), py::arg("vocab_size"), release())
        .def("encode", &Tokenizer::encode, py::arg("text"), release())
        .def("encode_batch", &Tokenizer::encode_batch, py::arg("texts"), py::arg("threads") = 0, release())
        .def("decode_bytes", [](const Tokenizer& t, const std::vector<Id>& ids) { return py::bytes(t.decode(ids)); }, py::arg("ids"))
        .def("decode", [](const Tokenizer& t, const std::vector<Id>& ids) { return t.decode(ids); }, py::arg("ids"))
        .def_property_readonly("merges", &Tokenizer::merges)
        .def_property_readonly("vocab_size", &Tokenizer::vocab_size);
}
