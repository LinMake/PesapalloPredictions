require(dplyr)
require(readxl)
player_drafts <- read_excel("Yliopisto/Ohjelmointi/OmatProjektit/Pesapallo/data/Pelaajasiirrot_2022.xlsx")
names(player_drafts) <- c("last_name","first_name","type","old_team","new_team","new_level","loan_time","home_team",
                          "start_date","start_time","draft_cancelling_date","draft_cancelling_time","raised_level","raised_level_date")
player_drafts$start_date <- as.Date(player_drafts$start_date , format = "%d.%m.%Y")
draft_target <- c("Täysseurasiirto – Superpesis, miesten Ykköspesis", "Määräaikainen seurasiirto – Superpesis, miesten Ykköspesis")
level_target <- "Miesten Superpesis"
# Need to get 2022 teams..

player_drafts_mens_super <- player_drafts %>%
  filter(type %in% draft_target | new_level == level_target) %>% # spesific drafts
  filter(start_date >= as.Date("24.04.2022", format = "%d.%m.%Y") &
           start_date <= as.Date("16.08.2022", format = "%d.%m.%Y"))


