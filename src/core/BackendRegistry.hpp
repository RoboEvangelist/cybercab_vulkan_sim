#pragma once
// Generic thread-safe mode and factory registries enabling open/closed
// drop-in replacement of every perception and planning pipeline stage.

#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cybercab {

/// Thread-safe registry of runtime-registered mode strings for YAML/CLI validation.
class CustomModeSet {
public:
  void registerMode(const std::string& mode) {
    if (mode.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    modes_.insert(mode);
  }

  void unregisterMode(const std::string& mode) {
    std::lock_guard<std::mutex> lock(mutex_);
    modes_.erase(mode);
  }

  bool contains(const std::string& mode) const {
    if (mode.empty()) return false;
    std::lock_guard<std::mutex> lock(mutex_);
    return modes_.count(mode) != 0u;
  }

private:
  mutable std::mutex mutex_;
  std::unordered_set<std::string> modes_;
};

/// Thread-safe factory creator registry returning creator copies without
/// holding the lock across user backend construction.
template <typename CreatorFn>
class BackendRegistry {
public:
  void registerCreator(const std::string& modeName, CreatorFn creator) {
    if (modeName.empty() || !creator) return;
    std::lock_guard<std::mutex> lock(mutex_);
    creators_[modeName] = std::move(creator);
  }

  void unregisterCreator(const std::string& modeName) {
    std::lock_guard<std::mutex> lock(mutex_);
    creators_.erase(modeName);
  }

  CreatorFn findCreator(const std::string& modeName) const {
    if (modeName.empty()) return CreatorFn{};
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = creators_.find(modeName);
    return (it != creators_.end()) ? it->second : CreatorFn{};
  }

private:
  mutable std::mutex mutex_;
  std::unordered_map<std::string, CreatorFn> creators_;
};

}  // namespace cybercab
