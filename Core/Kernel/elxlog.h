/*=========================================================================
 *
 *  Copyright UMC Utrecht and contributors
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *        http://www.apache.org/licenses/LICENSE-2.0.txt
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 *=========================================================================*/
#ifndef elxlog_h
#define elxlog_h

#include <cstdint> // For uint8_t.
#include <memory>  // For shared_ptr.
#include <string>
#include <sstream>

namespace elastix
{
/**
 * The log class provides a minimal logging interface for elastix itself. Each registration (or transformation) has its
 * own logger, in order to allow multiple registrations to run in parallel, each of them having its own log file and
 * log level.
 *
 * A `log` object is a handle to the data of a logger (its log file, its enabled outputs, and its log level). Copying
 * a `log` object is cheap: a copy shares the data of the original, so both of them write to the very same log file.
 * A default-constructed `log` object does not produce any output.
 *
 * The member functions that do the actual logging can be called from multiple threads at the same time.
 */
class log
{
private:
  // The data of a logger, shared between the logger and its copies.
  class shared_data;

public:
  enum class level : std::uint8_t
  {
    info,
    warn,
    err,
    off
  };

  /** Default-constructor, creates a logger that does not produce any output. */
  log();

  /** Creates a logger. Optionally enables log to file and/or log to stdout. */
  log(const std::string & log_filename,
      const bool          do_log_to_file,
      const bool          do_log_to_stdout,
      const level         log_level = {});

  /** Does setup this logger. Optionally enables log to file and/or log to stdout. Note that it does not affect any
   * copy that was made of this logger before calling this member function. */
  bool
  setup(const std::string & log_filename,
        const bool          do_log_to_file,
        const bool          do_log_to_stdout,
        const level         log_level = {});

  /** Disables the output of this logger and all of its copies, and closes its log file. */
  void
  reset();

  /** Does reset the specified logger at the end of its scope, according to the C++ "RAII" principle. Ensures that
   * the log file is closed then, even when there are still some copies of the logger around. */
  class guard
  {
  public:
    /** Stores a copy of the specified logger, to be reset later. */
    explicit guard(const log & logger);

    guard(const guard &) = delete;
    guard &
    operator=(const guard &) = delete;

    /** Does reset the logger. */
    ~guard();

  private:
    std::shared_ptr<shared_data> m_data;
  };

  ///@{
  /** Passes the message to the enabled outputs, depending on the log level. */
  void
  info(const std::string & message) const;
  void
  warn(const std::string & message) const;
  void
  error(const std::string & message) const;
  ///@}

  ///@{
  /** Retrieves the string from the specified stream and passes it to the enabled outputs, depending on the log level.
   */
  void
  info(const std::ostream & stream) const;
  void
  warn(const std::ostream & stream) const;
  void
  error(const std::ostream & stream) const;
  ///@}

  ///@{
  /** Passes the message only to the log file, not to stdout. */
  void
  info_to_log_file(const std::string & message) const;

  void
  info_to_log_file(const std::ostream & stream) const;
  ///@}

  ///@{
  /** Passes the message only to stdout, not to the log file. Only when log level is `info`, and `do_log_to_stdout` is
   * enabled */
  void
  info_to_stdout(const std::string & message) const;
  ///@}

private:
  // Null when this logger does not produce any output.
  std::shared_ptr<shared_data> m_data;
};

} // end namespace elastix

#endif
