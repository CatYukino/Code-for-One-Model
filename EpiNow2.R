library(EpiNow2)
library(tidyverse)
library(lubridate)
library(conflicted)

conflicts_prefer(dplyr::filter)
conflicts_prefer(dplyr::lag)
conflicts_prefer(EpiNow2::Gamma)

reporting_delay <- list(
  mean = convert_to_logmean(2, 1), mean_sd = 0.1,
  sd = convert_to_logsd(2, 1), sd_sd = 0.1,
  max = 10
)
generation_time <- Gamma(
  mean = 3.64, sd = 3.08,
  max = 14L
)
incubation_period <- LogNormal(
  meanlog = Normal(1.621, 0.0640),
  sdlog = Normal(0.418, 0.0691),
  max = 14L
)

reported_cases <- read_csv("D:\\python project\\20250819\\temp.csv")
reported_cases$date <- ymd(reported_cases$date)
head(reported_cases)

estimates <- epinow(
  data = reported_cases,
  generation_time = gt_opts(generation_time),
  delays = delay_opts(incubation_period, reporting_delay),
  rt = rt_opts(prior = LogNormal(mean = 2, sd = 0.2)),
  stan = stan_opts(cores = 4),
  verbose = interactive()
)

names(estimates)
knitr::kable(summary(estimates))
Rt <- summary(estimates, type = "parameters", params = "R")
head(Rt)
write_csv(Rt, "Australia_Rt.csv")
It <- summary(estimates, output = "estimated_reported_cases")
head(It)
write_csv(It, "Australia_It.csv")
plot(estimates)