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

// Its own header
#include "elxlog.h"

#include <cassert>
#include <fstream>
#include <iostream>
#include <mutex>

namespace elastix
{

class log::shared_data
{
public:
  shared_data(const std::string & log_filename,
              const bool          do_log_to_file,
              const bool          do_log_to_stdout,
              const log::level    log_level)
    : m_log_filename(log_filename)
    , m_is_logging_to_file(do_log_to_file)
    , m_is_logging_to_stdout(do_log_to_stdout)
    , m_level(log_level)
  {}

  void
  reset()
  {
    const std::lock_guard<std::mutex> lock(m_mutex);

    m_log_filename.clear();
    m_is_logging_to_file = false;
    m_is_logging_to_stdout = false;
    m_level = {};
    m_file_stream = {};
  }

  // Passes the message to the enabled outputs, when the level of the message is at least the log level of the logger.
  void
  to_enabled_outputs(const log::level message_level, const std::string & message)
  {
    const std::lock_guard<std::mutex> lock(m_mutex);

    if (m_level <= message_level)
    {
      if (m_is_logging_to_stdout)
      {
        to_stdout(message);
      }
      if (m_is_logging_to_file)
      {
        to_file(message);
      }
    }
  }

  void
  info_to_log_file(const std::string & message)
  {
    const std::lock_guard<std::mutex> lock(m_mutex);

    if (m_is_logging_to_file && (m_level == log::level::info))
    {
      to_file(message);
    }
  }

  void
  info_to_stdout(const std::string & message)
  {
    const std::lock_guard<std::mutex> lock(m_mutex);

    if (m_is_logging_to_stdout && (m_level == log::level::info))
    {
      to_stdout(message);
    }
  }

private:
  // Note: m_mutex must be locked by the caller.
  void
  to_file(const std::string & message)
  {
    if (!m_log_filename.empty())
    {
      if (!m_file_stream.is_open())
      {
        m_file_stream.open(m_log_filename);
      }
      m_file_stream << message << std::endl;
    }
  }

  static void
  to_stdout(const std::string & message)
  {
    // The standard output is shared by all loggers of the process.
    static std::mutex                 stdout_mutex{};
    const std::lock_guard<std::mutex> lock(stdout_mutex);
    std::cout << message << std::endl;
  }

  std::string   m_log_filename{};
  bool          m_is_logging_to_file{};
  bool          m_is_logging_to_stdout{};
  log::level    m_level{};
  std::ofstream m_file_stream{};

  // Protects all other data members.
  std::mutex m_mutex{};
};


namespace
{

std::string
get_string_from_stream(const std::ostream & stream)
{
  const auto * const outputstringstream = dynamic_cast<const std::ostringstream *>(&stream);

  if (outputstringstream)
  {
    return outputstringstream->str();
  }
  assert(!"Failed to convert std::ostream pointer to std::ostringstream pointer!");
  return "Failed to convert std::ostream pointer to std::ostringstream pointer";
}

} // namespace


log::log() = default;

log::log(const std::string & log_filename,
         const bool          do_log_to_file,
         const bool          do_log_to_stdout,
         const log::level    log_level)
  : m_data(std::make_shared<shared_data>(log_filename, do_log_to_file, do_log_to_stdout, log_level))
{}


bool
log::setup(const std::string & log_filename,
           const bool          do_log_to_file,
           const bool          do_log_to_stdout,
           const log::level    log_level)
{
  try
  {
    m_data = std::make_shared<shared_data>(log_filename, do_log_to_file, do_log_to_stdout, log_level);
    return true;
  }
  catch (const std::exception &)
  {
    return false;
  }
}


void
log::reset()
{
  if (m_data)
  {
    m_data->reset();
  }
}


log::guard::guard(const log & logger)
  : m_data(logger.m_data)
{}

log::guard::~guard()
{
  if (m_data)
  {
    m_data->reset();
  }
}


void
log::info(const std::string & message) const
{
  if (m_data)
  {
    m_data->to_enabled_outputs(level::info, message);
  }
}

void
log::warn(const std::string & message) const
{
  if (m_data)
  {
    m_data->to_enabled_outputs(level::warn, message);
  }
}

void
log::error(const std::string & message) const
{
  if (m_data)
  {
    m_data->to_enabled_outputs(level::err, message);
  }
}


void
log::info(const std::ostream & stream) const
{
  if (m_data)
  {
    m_data->to_enabled_outputs(level::info, get_string_from_stream(stream));
  }
}

void
log::warn(const std::ostream & stream) const
{
  if (m_data)
  {
    m_data->to_enabled_outputs(level::warn, get_string_from_stream(stream));
  }
}

void
log::error(const std::ostream & stream) const
{
  if (m_data)
  {
    m_data->to_enabled_outputs(level::err, get_string_from_stream(stream));
  }
}

void
log::info_to_log_file(const std::string & message) const
{
  if (m_data)
  {
    m_data->info_to_log_file(message);
  }
}

void
log::info_to_log_file(const std::ostream & stream) const
{
  if (m_data)
  {
    m_data->info_to_log_file(get_string_from_stream(stream));
  }
}

void
log::info_to_stdout(const std::string & message) const
{
  if (m_data)
  {
    m_data->info_to_stdout(message);
  }
}

} // end namespace elastix
