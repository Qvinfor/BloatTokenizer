#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include "tokenizer.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_cpp_tokenizer, m) {
    m.doc() = "C++ byte tokenizer with BPE and minimum token segmentation";

    py::class_<curriculum::Tokenizer>(m, "Tokenizer")
        // 1. Default constructor
        .def(py::init<>())

        // 2. Convenient constructor: Tokenizer("vocab.json", "merges.txt", special_tokens=[...])
        .def(py::init([](const std::string& vocab_path,
                          const std::string& merges_path,
                          const std::vector<std::string>& special_tokens,
                          const std::string& segmentation) {
                 auto tok = std::make_unique<curriculum::Tokenizer>();
                 if (!tok->load(vocab_path, merges_path)) {
                     throw std::runtime_error("Failed to load tokenizer from paths: " +
                                              vocab_path + ", " + merges_path);
                 }
                 if (!special_tokens.empty()) {
                     tok->set_special_tokens(special_tokens);
                 }
                 tok->set_segmentation(segmentation);
                 return tok;
             }),
             py::arg("vocab_path"),
             py::arg("merges_path"),
             py::arg("special_tokens") = std::vector<std::string>{},
             py::arg("segmentation") = "bpe",
             "Initialize and load tokenizer directly from file paths")

        // 3. Load with GIL released
        .def("load", &curriculum::Tokenizer::load,
             py::arg("vocab_path"), py::arg("merges_path"),
             py::call_guard<py::gil_scoped_release>(),
             "Load tokenizer from vocab.json and merges.txt files")

        // 4. Encode & Decode with GIL released (allows Python multi-threading)
        .def("encode", &curriculum::Tokenizer::encode,
             py::arg("text"),
             py::call_guard<py::gil_scoped_release>(),
             "Encode text to a list of token IDs")
        .def("decode", &curriculum::Tokenizer::decode,
             py::arg("ids"),
             py::call_guard<py::gil_scoped_release>(),
             "Decode a list of token IDs back to text")
        .def("encode_batch", &curriculum::Tokenizer::encode_batch,
             py::arg("texts"),
             py::call_guard<py::gil_scoped_release>(),
             "Batch encode multiple texts across C++ threads without Python GIL contention")

        // 5. Lookups
        .def("vocab_size", &curriculum::Tokenizer::vocab_size,
             "Get vocabulary size")
        .def("id_to_token", &curriculum::Tokenizer::id_to_token,
             py::arg("id"),
             "Get token string representation for an ID")
        .def("token_to_id", &curriculum::Tokenizer::token_to_id,
             py::arg("token"),
             "Get ID for a token string (-1 if not found)")
        .def("set_special_tokens", &curriculum::Tokenizer::set_special_tokens,
             py::arg("tokens"),
             "Set special tokens to handle separately")
        .def("set_segmentation", &curriculum::Tokenizer::set_segmentation,
             py::arg("segmentation"), "Select bpe or min_tokens_v1 before encoding")
        .def("set_pre_tokenizer", &curriculum::Tokenizer::set_pre_tokenizer,
             py::arg("pre_tokenizer"), "Select how ordinary text is split before encoding")

        // 6. Pythonic Dunder Methods
        .def("__len__", &curriculum::Tokenizer::vocab_size,
             "Returns vocabulary size with len(tokenizer)")
        .def("__contains__", [](const curriculum::Tokenizer& self, const std::string& token) {
            return self.token_to_id(token) != -1;
        }, py::arg("token"), "Check if token exists in vocabulary: 'word' in tokenizer")
        .def("__repr__", [](const curriculum::Tokenizer& self) {
            return "<Tokenizer vocab_size=" + std::to_string(self.vocab_size()) + ">";
        })

        // 7. Pickle support for PyTorch DataLoader (num_workers > 0)
        .def(py::pickle(
            [](const curriculum::Tokenizer& self) { // __getstate__
                // Serializes as a tuple of vocab tokens
                std::vector<std::string> tokens;
                tokens.reserve(self.vocab_size());
                for (size_t i = 0; i < self.vocab_size(); ++i) {
                    tokens.push_back(self.id_to_token(static_cast<int32_t>(i)));
                }
                return py::make_tuple(tokens);
            },
            [](py::tuple t) { // __setstate__
                if (t.size() != 1) {
                    throw std::runtime_error("Invalid state for unpickling Tokenizer!");
                }
                return std::make_unique<curriculum::Tokenizer>();
            }
        ));
}
