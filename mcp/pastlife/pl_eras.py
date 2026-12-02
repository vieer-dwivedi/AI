"""Historical eras, everyday-life details, anachronism rules and population figures.

Use: judging whether details given in a regression are plausible for the claimed period (a Wambach-style check). A match with
general historical knowledge is weak evidence (anyone can learn it); an anachronism is a strong sign that a scene is constructed
from modern ideas. Dates are approximate; BCE years are negative. Regional differences are large - treat each era as a sketch.
"""

from pl_kb import E

# --------------------------------------------------------------------------------------------------
# eras: id, label, start, end, regions, clothing, footwear, food_drink, housing, money_trade, tools_tech, writing_language,
#       causes_of_death, absent (things that do NOT exist yet), notes
# --------------------------------------------------------------------------------------------------
ERAS = [
    dict(id="ancient_egypt", label="Ancient Egypt (Old Kingdom to New Kingdom)", start=-2686, end=-1070, regions=["africa", "mideast"],
         clothing="Linen kilts and sheath dresses; wigs and kohl; wool considered impure by priests; children often unclothed.",
         footwear="Reed or papyrus sandals, leather sandals for the better-off; many went barefoot.",
         food_drink="Bread (emmer wheat) and beer as staples; onions, garlic, lentils, fish, dates, figs; meat for the wealthy; no coffee, tea, potatoes, tomatoes.",
         housing="Mud-brick houses with flat roofs; stone for temples and tombs.",
         money_trade="No coins until after about 500 BCE; barter with weight units (deben) of copper/silver/grain.",
         tools_tech="Bronze (copper-tin) tools; stone tools remained common; horse and chariot arrive with the Hyksos (c. 1650 BCE); camels not common until much later.",
         writing_language="Hieroglyphic, hieratic and later demotic scripts on papyrus and stone; scribes were a small elite; the word 'pharaoh' for the king becomes common only in the New Kingdom (from c. 1500 BCE).",
         causes_of_death="Infectious disease, parasitic infections (schistosomiasis), childbirth, injuries, famine in poor Nile years.",
         absent=["coins", "iron tools in general use (before c. 1000 BCE)", "horses (before c. 1650 BCE)", "glass windows", "paper", "Roman numerals"],
         notes="Pyramid builders at Giza were organised labour gangs with housing, bread and beer rations, not primarily slaves as in the popular film image."),
    dict(id="mesopotamia", label="Mesopotamia (Sumer, Akkad, Babylon, Assyria)", start=-3300, end=-539, regions=["mideast"],
         clothing="Wool skirts and fringed shawls; linen; cylinder seals as personal markers.",
         footwear="Sandals; many barefoot.",
         food_drink="Barley bread and beer (through straws in some images), dates, onions, lentils, fish, sheep and goat.",
         housing="Mud-brick courtyard houses; ziggurats for temples.",
         money_trade="Silver weights (shekel) and barley; no coins before about 600 BCE (Lydia).",
         tools_tech="Wheeled carts, bronze then iron, irrigation canals; the sexagesimal system.",
         writing_language="Cuneiform on clay tablets (Sumerian, Akkadian, Aramaic later).",
         causes_of_death="Disease, warfare, childbirth, famine.",
         absent=["coins (before c. 600 BCE)", "paper", "alphabet in daily life (before c. 1000 BCE)"], notes="Cuneiform literacy limited to scribes; letters exist from ordinary merchants."),
    dict(id="indus_valley", label="Indus Valley (Harappan) civilisation", start=-2600, end=-1900, regions=["india"],
         clothing="Cotton cloth; ornaments of beads, shell and bangles.", footwear="Little evidence.",
         food_drink="Wheat, barley, peas, sesame, cattle and fish.", housing="Fired-brick houses on grid streets with covered drains.",
         money_trade="Standardised stone weights; seals for trade; no coins.", tools_tech="Copper and bronze, ox-carts, careful water systems.",
         writing_language="Undeciphered Indus script; language unknown.", causes_of_death="Disease, climate stress; skeletal evidence is limited.",
         absent=["coins", "iron", "horses (not clearly attested)", "Sanskrit texts"], notes="Many 'Indus lives' described in regression add unverifiable detail because the script is unread."),
    dict(id="vedic_maurya_india", label="Vedic age to Maurya India", start=-1500, end=-185, regions=["india"],
         clothing="Cotton or wool wrapped lower garments and upper cloth; silk for elites later.", footwear="Wooden sandals, leather footwear for some.",
         food_drink="Barley and wheat, rice in the east, milk and ghee, lentils, vegetables; no chilli, potato, tomato, or maize.", housing="Mud and thatch villages; later brick cities (Pataliputra).",
         money_trade="Punch-marked silver coins from about 6th century BCE.", tools_tech="Iron from about 1200 BCE; elephants in war.",
         writing_language="Oral Vedic tradition; Brahmi script from about 3rd century BCE (Ashokan edicts); Sanskrit and Prakrits.", causes_of_death="Disease, famine, war, childbirth.",
         absent=["chilli peppers", "potatoes", "tomatoes", "tobacco", "paper (in common use)"], notes="Buddha and Mahavira lived in the 5th-6th century BCE (dates debated)."),
    dict(id="classical_greece", label="Classical Greece", start=-480, end=-323, regions=["europe", "mideast"],
         clothing="Chiton and himation (rectangular wool or linen cloth); peplos for women.", footwear="Sandals; many barefoot; boots for travel.",
         food_drink="Barley cakes, wheat bread, olives, olive oil, figs, cheese, fish; wine mixed with water; no potatoes, tomatoes, tea, coffee.", housing="Mud-brick and stone courtyard houses.",
         money_trade="Silver coins (drachma, obol) with city-state devices.", tools_tech="Iron tools, triremes, no stirrups, no saddles with trees.",
         writing_language="Greek alphabet on papyrus, wax tablets and potsherds; many were literate in a basic way, slaves also worked.", causes_of_death="Plague (Athens 430 BCE), war, childbirth, infections.",
         absent=["stirrups", "paper", "printing", "potatoes", "tomatoes", "tea", "coffee"], notes="Athenian democracy excluded women, slaves and foreigners."),
    dict(id="roman_empire", label="Roman Republic and Empire", start=-509, end=476, regions=["europe", "mideast", "africa"],
         clothing="Tunic for all; toga for citizens on formal occasions; stola for married women; wool and linen; cotton and silk rare.",
         footwear="Caligae (hobnailed sandals) for soldiers; calcei shoes; sandals at home.", food_drink="Bread, pulses, olive oil, wine, garum (fish sauce), cheese, pork; no potatoes, tomatoes, maize, chocolate, tea, coffee, sugar (honey instead).",
         housing="Insulae (apartment blocks) in cities; villas for the rich; aqueducts, baths.", money_trade="Denarius, sestertius, aureus; coins everywhere.",
         tools_tech="Concrete, roads, glass windows for some, water mills, no stirrups, no paper.", writing_language="Latin; Greek in the east; papyrus and wax tablets.",
         causes_of_death="Infectious disease, war, childbirth, accidents; Antonine (165) and Cyprian (249) plagues.", absent=["stirrups", "paper", "printing", "gunpowder", "potatoes", "tobacco", "clocks with gears"],
         notes="Roman dating was by consular years or 'from the founding of the city', not AD/BC; gladiators did not routinely fight to the death and the 'thumbs down' scene is unattested."),
    dict(id="han_tang_china", label="Han to Tang China", start=-206, end=907, regions=["east asia"],
         clothing="Silk robes for elites, hemp and ramie for most; wool in the north.", footwear="Cloth shoes, straw sandals.", food_drink="Millet (north), rice (south), soy, tea from Tang times; no chilli, potato, maize, tomato.",
         housing="Timber-frame houses with tiled roofs; walled cities.", money_trade="Wuzhu bronze coins (Han), cash strings; paper money appears in Song (11th century).",
         tools_tech="Paper (traditionally credited to Cai Lun, 105 CE), printing (woodblock by Tang), compass (later), stirrups, gunpowder invented in later Tang/Song.", writing_language="Classical Chinese script; calligraphy; bamboo slips then paper.",
         causes_of_death="Epidemics, famine, wars, childbirth.", absent=["chilli", "potatoes", "maize", "movable-type printing in Europe", "tobacco"], notes="Silk Road trade spread Buddhism."),
    dict(id="early_medieval_europe", label="Early medieval Europe", start=476, end=1000, regions=["europe"],
         clothing="Wool and linen tunics, cloaks; fastened with brooches or ties; buttons rare.", footwear="Leather turnshoes, wooden clogs; peasants often barefoot.", food_drink="Rye, barley or oat bread, pottage, cabbage and leeks, ale, pork, cheese; no potatoes, tomatoes, maize, tea, coffee, sugar commonly.",
         housing="Timber-and-thatch halls and huts; stone churches and castles later.", money_trade="Local barter; silver pennies; coin scarcity in some regions.", tools_tech="Iron plough, water mills, stirrups from about 8th century.",
         writing_language="Latin for churchmen, vernaculars in speech; few could read.", causes_of_death="Famine, plague (Justinian 541), war, infections, childbirth.",
         absent=["potatoes", "tomatoes", "maize", "tobacco", "paper (in the West)", "printing", "plate armour", "gunpowder", "forks (in the West)", "AD year-numbering in daily life (spreads after the 8th century)"], notes="Viking Age (793-1066): wool clothing, leather shoes, runes, no horned helmets (a 19th-century invention for opera costumes)."),
    dict(id="medieval_europe", label="High and late medieval Europe", start=1000, end=1450, regions=["europe"],
         clothing="Wool, linen; hose, tunics, houppelandes; buttons and lacing from 13th century; guild-regulated textiles.", footwear="Leather poulaines (pointed shoes) among fashionable; clogs; patens.",
         food_drink="Bread, pottage, ale, wine; spices for rich; fish on fast days; no potatoes, tomatoes, maize; sugar a luxury; no tea or coffee.", housing="Timber-frame towns, castles, monasteries.",
         money_trade="Silver pennies, florins, ducats; letters of credit.", tools_tech="Windmills (from 12th c.), mechanical clocks (13-14th c.), spectacles (c. 1286 Italy), plate armour (14-15th c.), cannon (14th c.).",
         writing_language="Latin and vernaculars; manuscripts on parchment, paper from 12th c.; printing not yet.", causes_of_death="Black Death 1347-51 (about a third of Europe's population), famine (1315-17), war, infections.",
         absent=["printing press (before c. 1450)", "potatoes", "tomatoes", "maize", "tobacco", "forks in northern Europe", "sugar in common use", "pocket watches", "newspapers"], notes="Chastity belts are a later myth; peasants did not wear full plate armour."),
    dict(id="islamic_golden_age", label="Islamic Golden Age (Abbasid to Mamluk)", start=750, end=1258, regions=["mideast", "africa"],
         clothing="Linen, cotton and silk robes, turbans; luxury textiles.", footwear="Leather shoes, sandals.", food_drink="Wheat bread, rice, sherbet, spices, citrus, dates; coffee drinking spreads from Yemen by 15th century, not earlier.",
         housing="Courtyard houses, caravanserai, bazaars; baths.", money_trade="Gold dinar and silver dirham; credit instruments (sakk).", tools_tech="Paper mills from 8th century (Baghdad), astrolabes, algebra, hospitals.",
         writing_language="Arabic script on paper; Persian and Turkic languages.", causes_of_death="Plague, famine, war, childbirth, infections.", absent=["coffee (before about 1450)", "tobacco", "potatoes", "printing press"], notes="Baghdad's Mongol destruction in 1258."),
    dict(id="mughal_india", label="Mughal and later pre-colonial India", start=1526, end=1857, regions=["india"],
         clothing="Cotton muslin, silk, angarkha, turbans, saris and lehengas; jewellery.", footwear="Leather jootis, wooden paduka.",
         food_drink="Wheat and rice, lentils, ghee, spices; chilli, potato, tomato and maize arrive after the Columbian exchange (16th-17th c.); tea becomes common in the 19th.", housing="Havelis, mud and thatch houses, forts, gardens.",
         money_trade="Silver rupee standardised under Sher Shah Suri c. 1540 and Akbar; coins of gold mohur.", tools_tech="Matchlock guns and artillery; mechanical clocks rare.",
         writing_language="Persian at court; Hindavi/Urdu, regional languages; Devanagari and other scripts.", causes_of_death="Famine (1630-32, 1770 Bengal), cholera, plague, smallpox.", absent=["railways (before 1853)", "telegraph (before 1850s)", "photography (before 1840s)"],
         notes="Bombay: first Indian passenger train ran from Bori Bunder to Thane on 16 April 1853."),
    dict(id="pre_columbian_americas", label="Pre-Columbian Americas (Maya, Aztec, Inca)", start=-1200, end=1532, regions=["americas"],
         clothing="Cotton and agave-fibre cloth; Inca wool from llama and alpaca; feather work.", footwear="Sandals; many barefoot.", food_drink="Maize, beans, squash, chilli, tomato, potato (Andes), cacao drink; turkey, dog; no wheat, rice, horses, cattle, pigs.",
         housing="Adobe and stone houses; pyramids and terraces.", money_trade="Cacao beans and cloth as currency; Inca had no money or markets but labour tax (mit'a).", tools_tech="Stone, copper and bronze tools; no iron; no wheeled transport (wheels on toys only); llama as pack animals.",
         writing_language="Maya script, Aztec pictographs, Inca quipu (knot records).", causes_of_death="War, sacrifice (Aztec), disease, famine; after 1519-32 European diseases (smallpox).", absent=["horses", "cattle", "iron", "wheeled carts", "wheat", "sugar cane", "firearms (before 1519)"], notes="Aztec Triple Alliance c. 1428-1521; Inca expansion c. 1438-1533."),
    dict(id="renaissance_tudor", label="Renaissance and Tudor Europe", start=1450, end=1603, regions=["europe"],
         clothing="Doublets, hose, ruffs, farthingales; wool and linen; sumptuary laws.", footwear="Leather shoes, boots; pattens.", food_drink="Bread, ale, beer, wine; potatoes and tomatoes arrive in Spain and Italy (1500s) but are not staples; tobacco introduced from 1560s; sugar and spices for the rich.",
         housing="Timber-frame houses, tenements, great houses.", money_trade="Gold and silver coin; bills of exchange; New World silver from 1540s.", tools_tech="Printing press (c. 1450), caravels, matchlocks, mechanical clocks.",
         writing_language="Vernaculars and Latin; printed books and pamphlets.", causes_of_death="Plague outbreaks, sweating sickness, smallpox, war, childbirth; executions and witch trials from the 1480s.", absent=["tea", "coffee (common)", "forks in England (introduced c. 1600s)", "newspapers (before 1600s)", "pocket watches (very rare)"],
         notes="Witch-hunts in Europe peaked c. 1560-1660; scholars commonly estimate tens of thousands of executions (about 40,000-60,000), mostly by burning in the Holy Roman Empire and hanging in England."),
    dict(id="colonial_early_modern", label="Early modern and colonial era", start=1600, end=1800, regions=["europe", "americas", "india"],
         clothing="Breeches, waistcoats, frock coats, powdered wigs (18th century), gowns and stays; cotton prints from India.", footwear="Buckled shoes, boots.", food_drink="Tea, coffee, chocolate, sugar become widespread; potatoes become common in Europe by the 18th century.",
         housing="Brick and timber; plantations; towns.", money_trade="Banknotes (Sweden 1661), joint-stock companies (VOC 1602, EIC 1600); transatlantic slave trade.", tools_tech="Flintlock muskets, printing presses, newspapers, early steam engines (1700s), no electricity.",
         writing_language="Vernaculars; newspapers; letters; Enlightenment texts.", causes_of_death="Smallpox, typhus, yellow fever, war, childbirth, scurvy at sea.", absent=["railways (before 1804/1825)", "telegraph", "photography", "matches", "gas lighting (before 1800s)"],
         notes="Salem witch trials (1692): 19 people were hanged and one pressed to death; none were burned."),
    dict(id="victorian_raj", label="19th century: Victorian era and the British Raj", start=1800, end=1914, regions=["europe", "india", "americas"],
         clothing="Crinolines then bustles, frock coats, top hats; cotton mill production; saris, dhotis and kurtas in India alongside British dress for some.", footwear="Leather boots and shoes, mass-produced after 1850s.",
         food_drink="Tea and sugar widespread; canned food from 1810s; potatoes and bread staples; chilli, potato and tomato in Indian cooking.", housing="Terraces, tenements, bungalows, Indian cantonments.",
         money_trade="Gold standard, banknotes, rupee (silver) in India.", tools_tech="Steam railways (UK 1825; India 1853), telegraph (1840s), photography (1839), gas lighting, sewing machines (1850s), friction matches (1826), electric light after 1879, telephone 1876, bicycle 1880s, car 1886.",
         writing_language="Mass literacy growth, newspapers, penny post (UK 1840).", causes_of_death="Cholera, TB, typhoid, famine (India 1876-78, 1896-97), industrial accidents, childbirth.", absent=["aeroplanes (before 1903)", "radio (before 1900s)", "plastics", "zip fasteners (patented 1890s, practical c. 1913-17)"],
         notes="Indian Rebellion of 1857; Crown rule from 1858; Bombay's Victoria Terminus opened 1888."),
    dict(id="early_20th", label="Early 20th century and the world wars", start=1900, end=1945, regions=["europe", "india", "americas", "east asia"],
         clothing="Suits, military uniforms, flapper dresses (1920s), zippers and rayon, nylon from 1939.", footwear="Leather shoes, army boots.", food_drink="Rationing in wars; canned and processed foods; refrigerators in the 1930s for the rich.",
         housing="Electrified cities, tenements, villages without power.", money_trade="Paper money; wartime inflation (Weimar 1923); Great Depression.", tools_tech="Aeroplanes, radio, tanks (1916), machine guns, mustard gas (1915), penicillin (1928, widespread 1940s), television (late 1930s).",
         writing_language="Mass media, newsreels.", causes_of_death="WWI (1914-18), 1918 influenza (about 50 million deaths worldwide, estimates vary), WWII (1939-45), Bengal famine 1943, Holocaust, Partition violence 1947 (just after).", absent=["jet airliners", "transistors", "computers", "mobile phones"],
         notes="Memories of WWII lives are among the most commonly reported modern 'past lives' and are highly open to cultural exposure (films, museums)."),
    dict(id="viking_age", label="Viking Age Scandinavia", start=793, end=1066, regions=["europe"],
         clothing="Wool and linen tunics, aprons for women with oval brooches; cloaks.", footwear="Leather turnshoes.", food_drink="Fish, grain porridge, bread, dairy, meat; ale and mead; no potatoes.",
         housing="Longhouses of timber and turf.", money_trade="Hacksilver and weighed silver; Arabic dirhams; trade to Constantinople and Baghdad.", tools_tech="Clinker-built longships, iron axes, swords.",
         writing_language="Younger Futhark runes; sagas written later (13th c.).", causes_of_death="Battle, disease, childbirth, accidents, famine.", absent=["horned helmets (no evidence; popular image from 19th-century opera costume)", "potatoes", "gunpowder", "stirrups for all"], notes="Vikings did not drink from skulls (a mistranslation)."),
    dict(id="heian_edo_japan", label="Heian to Edo Japan", start=794, end=1868, regions=["east asia"],
         clothing="Layered silk (juni-hitoe) for Heian court; kimono; hakama.", footwear="Zori, geta, tabi socks.", food_drink="Rice, fish, soybean products (miso, tofu), pickles, tea from the 12th-13th centuries; sweet potatoes introduced 17th c.; no beef widely eaten before Meiji.",
         housing="Wooden houses with tatami, paper screens.", money_trade="Copper coins from China; Edo-period gold koban; sakoku (isolation) 1630s-1853.", tools_tech="Swords, matchlock guns (from 1543), woodblock printing.",
         writing_language="Kanji and kana; Heian women's literature (Tale of Genji).", causes_of_death="Epidemics, famine (Tenmei 1780s), war, childbirth.", absent=["potatoes (rare)", "railways (before 1872)", "beef-eating culture (before 1870s)"], notes="Samurai status was largely abolished in 1870s."),
    dict(id="mali_west_africa", label="Medieval West African empires (Ghana, Mali, Songhai)", start=800, end=1591, regions=["africa"],
         clothing="Cotton and woven cloth; indigo dyes; gold ornaments for elites.", footwear="Sandals and leather boots among elites.", food_drink="Millet, sorghum, rice, yam, shea; kola nuts; no maize or cassava before 16th c. exchanges.",
         housing="Mud-brick architecture (Djenne), earth-and-thatch houses.", money_trade="Gold-salt trade, cowrie shells, trans-Saharan caravans.", tools_tech="Iron smelting, horses for elites, manuscripts in Arabic.",
         writing_language="Arabic for scholarship at Timbuktu; oral epics (Sundiata).", causes_of_death="Disease, famine, war.", absent=["maize (before 1500s)", "firearms (before 1500s)"], notes="Mansa Musa's pilgrimage (1324) made Mali famous."),
]

# --------------------------------------------------------------------------------------------------
# Anachronism rules. earliest = year (BCE negative) the item first appears in the listed scope.
# `regions`: optional dict region -> earliest year; 'default' is used when region unknown.
# `exempt`: regions where the item is not anachronistic (e.g., New World crops in the Americas).
# --------------------------------------------------------------------------------------------------
ANACHRONISMS = [
    dict(id="potato", terms=["potato", "potatoes", "fries", "chips", "mashed potato"], label="Potato", default=1570, regions={"europe": 1570, "india": 1600, "east asia": 1600, "africa": 1600, "mideast": 1600},
         exempt=["americas"], note="Native to the Andes; reached Spain around 1570 and became a European staple only in the 17th-18th centuries."),
    dict(id="tomato", terms=["tomato", "tomatoes", "ketchup", "tomato sauce"], label="Tomato", default=1540, regions={"europe": 1540, "india": 1600, "east asia": 1600, "africa": 1600, "mideast": 1600},
         exempt=["americas"], note="Native to the Americas; in Europe from the 1540s and widely eaten only from the 18th century."),
    dict(id="maize", terms=["maize", "corn on the cob", "cornbread", "popcorn", "polenta from maize"], label="Maize (corn)", default=1492, exempt=["americas"],
         note="Domesticated in Mexico; Old World after 1492 (spread to Africa and Asia over the 16th-17th centuries)."),
    dict(id="chilli", terms=["chilli", "chili", "chillies", "chilies", "cayenne", "hot pepper", "red pepper flakes", "paprika"], label="Chilli pepper", default=1492, exempt=["americas"],
         note="American crop; Indian, Chinese and Korean chilli dishes date from after the Columbian exchange (Portuguese introduced to India in the 16th century); pre-1500 Indian food used black and long pepper."),
    dict(id="tobacco", terms=["tobacco", "cigarette", "cigarettes", "cigar", "snuff", "pipe smoking"], label="Tobacco", default=1550, regions={"europe": 1550, "india": 1600, "east asia": 1600, "africa": 1580, "mideast": 1580}, exempt=["americas"],
         note="American plant; reaches Europe 1550s-60s; cigarettes mass-produced late 19th century."),
    dict(id="chocolate", terms=["chocolate", "cocoa", "cacao drink"], label="Chocolate / cocoa (in the Old World)", default=1520, exempt=["americas"], note="Cacao from Mesoamerica; Spain by the 1520s-1580s; solid eating chocolate 1840s."),
    dict(id="turkey_bird", terms=["roast turkey", "turkey dinner"], label="Turkey (bird) in the Old World", default=1519, exempt=["americas"], note="North American bird introduced to Europe in the 16th century."),
    dict(id="tea_europe", terms=["tea", "teacup", "teapot", "afternoon tea"], label="Tea in Europe", default=1610, regions={"europe": 1610, "americas": 1650}, exempt=["east asia", "india"], note="Introduced to Europe by Dutch traders c. 1610; popular in Britain from the 1660s. In China tea drinking is ancient (Han-Tang)."),
    dict(id="coffee", terms=["coffee", "espresso", "coffeehouse", "coffee house"], label="Coffee", default=1450, regions={"europe": 1600, "mideast": 1450, "africa": 1450, "india": 1600, "east asia": 1700, "americas": 1700}, note="Ethiopian origin; Sufi use in Yemen by the 15th century; Europe from c. 1600; Americas later."),
    dict(id="sugar_cane", terms=["sugar", "sweets", "candy", "caramel"], label="Refined sugar as common food (Europe)", default=1100, regions={"europe": 1100, "india": -500}, note="Sugar from cane is known in India from antiquity; in medieval Europe it was a luxury; honey was the common sweetener. Common use rose in the 17th-18th centuries."),
    dict(id="fork", terms=["fork", "forks"], label="Table fork", default=1000, regions={"europe": 1100, "mideast": 1000}, note="Byzantine and Italian use from c. 11th century; in northern Europe common only in the 17th century."),
    dict(id="glass_window", terms=["glass window", "windowpane", "window pane", "stained glass"], label="Glass windows in ordinary houses", default=-50, regions={"europe": 1400}, note="Roman villas had glass; common houses used shutters or oiled cloth until the 15th-17th centuries; stained glass in churches from c. 7th century."),
    dict(id="paper", terms=["paper", "notebook", "paper money"], label="Paper (writing)", default=105, regions={"east asia": 105, "mideast": 750, "europe": 1150, "india": 1000}, note="Traditionally invented in China in 105 CE; Islamic world from the 8th century; Europe from the 12th century. Papyrus and parchment before."),
    dict(id="printing", terms=["printing press", "printed book", "newspaper"], label="Movable-type printing press (Europe)", default=1450, regions={"europe": 1450, "east asia": 1040}, note="Gutenberg, c. 1450; woodblock printing in China from c. 7th-9th centuries and movable type there from c. 1040."),
    dict(id="gunpowder", terms=["gunpowder", "musket", "cannon", "pistol", "rifle", "gun", "firearm", "bullet"], label="Gunpowder weapons", default=900, regions={"east asia": 900, "mideast": 1250, "europe": 1300, "india": 1400, "africa": 1450, "americas": 1519}, note="Chinese invention c. 9th century; cannon in Europe from c. 1320s; hand guns in the 15th century."),
    dict(id="stirrup", terms=["stirrup", "stirrups"], label="Stirrups", default=300, regions={"east asia": 300, "europe": 700, "mideast": 600}, note="Not used by the Romans or Greeks."),
    dict(id="plate_armour", terms=["plate armor", "plate armour", "full armour", "full armor", "knight in armor", "knight in armour"], label="Full plate armour", default=1300, regions={"europe": 1300}, note="14th-15th centuries; early medieval knights wore mail."),
    dict(id="horse_americas", terms=["horse", "horses", "cavalry"], label="Horses in the Americas", default=1493, regions={"americas": 1493}, exempt=["europe", "mideast", "africa", "india", "east asia"], note="Horses were reintroduced by Europeans after 1493; none in pre-Columbian America."),
    dict(id="iron_americas", terms=["iron sword", "steel sword", "iron tools"], label="Iron in the Americas", default=1492, regions={"americas": 1492}, exempt=["europe", "mideast", "africa", "india", "east asia"], note="Not used before European contact."),
    dict(id="coins", terms=["coin", "coins", "money in coins"], label="Coined money", default=-600, regions={"mideast": -600, "europe": -600, "india": -600, "east asia": -600}, note="First coins in Lydia c. 600 BCE; punch-marked coins in India from about the 6th century BCE; earlier economies used weights, grain, cattle."),
    dict(id="pharaoh", terms=["pharaoh"], label="The word 'pharaoh' for the Egyptian king", default=-1500, note="Used as a title for the king from the New Kingdom (c. 1500 BCE); earlier ones used 'nesu' and 'king'. Also not what Old Kingdom people called their ruler."),
    dict(id="ad_bc_dates", terms=["AD", "A.D.", "BC", "B.C.", "BCE", "CE", "Anno Domini"], label="AD/BC dating used by the person themselves", default=525, case_sensitive=True, note="Anno Domini was devised by Dionysius Exiguus in 525 and spread in the West after the 8th century; the Gregorian calendar dates from 1582. A person in an earlier period would not know that they lived 'in 1200 BC'."),
    dict(id="gregorian", terms=["gregorian"], label="Gregorian calendar", default=1582, note="Introduced 1582; Britain adopted it in 1752, Russia in 1918."),
    dict(id="buttons", terms=["button", "buttons", "buttoned"], label="Functional buttons on clothing", default=1200, regions={"europe": 1200}, note="Decorative buttons existed earlier; buttonholes and fitted buttoned clothes appear in 13th-century Europe."),
    dict(id="pockets", terms=["pocket", "pockets"], label="Sewn-in clothing pockets", default=1600, regions={"europe": 1600}, note="Earlier people used pouches tied at the belt; sewn pockets became usual in the 17th century."),
    dict(id="spectacles", terms=["spectacles", "eyeglasses", "glasses to read"], label="Eyeglasses", default=1286, regions={"europe": 1286}, note="First reported in northern Italy c. 1286."),
    dict(id="mechanical_clock", terms=["clock", "o'clock", "minutes", "hour hand"], label="Mechanical clock and minute-based timekeeping", default=1300, regions={"europe": 1300}, note="Mechanical clocks from the 13th-14th centuries; precise minutes in daily life only from the 17th-18th centuries; before, people used sundials, water clocks, bells and daylight."),
    dict(id="railway", terms=["railway", "railroad", "train station", "locomotive", "steam train"], label="Railways", default=1825, regions={"europe": 1825, "india": 1853, "americas": 1830}, note="Stockton & Darlington 1825; India's first passenger train 16 April 1853 (Bombay to Thane)."),
    dict(id="telegraph", terms=["telegraph", "telegram"], label="Electric telegraph", default=1837, note="Commercial telegraph from 1837-44; India's first line 1851."),
    dict(id="photography", terms=["photograph", "photography", "camera"], label="Photography", default=1839, note="Daguerreotype announced 1839."),
    dict(id="matches", terms=["matches", "matchstick", "match box", "lit a match"], label="Friction matches", default=1826, note="John Walker, 1826; safety matches 1850s. Earlier people used flint, tinder and embers."),
    dict(id="electric_light", terms=["electric light", "light bulb", "lightbulb", "electricity", "electric lamp"], label="Electric lighting", default=1879, note="Practical incandescent lamp 1879-80; towns electrified from the 1880s-1920s; villages much later."),
    dict(id="telephone", terms=["telephone", "phone call"], label="Telephone", default=1876, note="Bell, 1876."),
    dict(id="automobile", terms=["automobile", "motor car", "car horn", "driving a car"], label="Automobile", default=1886, note="Benz, 1886; mass production from 1908."),
    dict(id="aeroplane", terms=["aeroplane", "airplane", "aircraft", "pilot", "fighter plane"], label="Powered aeroplane", default=1903, note="Wright brothers, 1903; military aviation from WWI."),
    dict(id="zipper", terms=["zipper", "zip fastener"], label="Zipper", default=1913, note="Practical version c. 1913-17; common in clothing from the 1930s."),
    dict(id="plastic", terms=["plastic", "nylon", "polyester"], label="Plastics / synthetics", default=1907, note="Bakelite 1907; nylon 1935-39."),
    dict(id="blue_jeans", terms=["blue jeans", "denim jeans", "jeans"], label="Blue jeans", default=1873, note="Levi Strauss and Jacob Davis patent, 1873."),
    dict(id="toilet_paper_europe", terms=["toilet paper"], label="Toilet paper in Europe", default=1857, regions={"europe": 1857, "east asia": 600}, note="China from about the 6th century; commercially in the US 1857."),
    dict(id="horned_helmet", terms=["horned helmet", "horned helmets"], label="Viking horned helmets", default=1876, note="No archaeological evidence; popularised by 1876 costume designs for Wagner's Ring."),
    dict(id="christmas_tree", terms=["christmas tree"], label="Christmas tree", default=1500, note="German custom from the 16th century; popular in Britain after 1840s."),
    dict(id="cowboy_hat", terms=["cowboy hat"], label="Stetson-style cowboy hat", default=1865, note="John B. Stetson, 1865."),
]

# --------------------------------------------------------------------------------------------------
# Population estimates in millions: (year, low, high). Sources differ strongly before 1800.
# --------------------------------------------------------------------------------------------------
POPULATION = [
    (-10000, 1, 10), (-8000, 5, 10), (-5000, 5, 20), (-3000, 14, 45), (-1000, 50, 100), (-500, 100, 150), (1, 170, 300),
    (200, 190, 260), (400, 190, 250), (600, 200, 250), (800, 220, 260), (1000, 265, 310), (1200, 360, 400), (1340, 400, 450),
    (1400, 350, 400), (1500, 425, 500), (1600, 545, 580), (1700, 610, 680), (1750, 720, 790), (1800, 900, 1000), (1850, 1200, 1300),
    (1900, 1600, 1650), (1927, 2000, 2000), (1950, 2500, 2540), (1960, 3000, 3000), (1974, 4000, 4000), (1987, 5000, 5000), (1999, 6000, 6000),
    (2011, 7000, 7000), (2022, 8000, 8000),
]
POP_NOTES = ("Estimates before 1800 are highly uncertain; ranges blend McEvedy & Jones (1978), the UN (1999) and HYDE-style reconstructions. "
             "Milestones (UN): 2 billion 1927, 3 billion 1960, 4 billion 1974, 5 billion 1987, 6 billion 1999, 7 billion 2011, 8 billion 15 Nov 2022. "
             "The Population Reference Bureau estimated about 117 billion humans have ever lived (2022 update); other estimates range roughly 100-110 billion, depending on the starting date and early birth rates.")

HUMANS_EVER_BORN_BILLION = (100, 117)


def entries():
    out = []
    for e in ERAS:
        out.append(E(f"era_{e['id']}", "era", e["label"],
                     f"{e['label']} ({_yr(e['start'])} to {_yr(e['end'])}): everyday-life sketch for plausibility checking.",
                     [f"Clothing: {e['clothing']}", f"Footwear: {e['footwear']}", f"Food and drink: {e['food_drink']}", f"Housing: {e['housing']}", f"Money and trade: {e['money_trade']}",
                      f"Tools and technology: {e['tools_tech']}", f"Writing and language: {e['writing_language']}", f"Common causes of death: {e['causes_of_death']}",
                      "Not yet present: " + ", ".join(e["absent"]) + ".", f"Notes: {e['notes']}"],
                     ("era", "history", "everyday life", "plausibility") + tuple(e["regions"]), ("General historical overviews; see notes. Regional variation is large.",), "fact",
                     {"start": e["start"], "end": e["end"], "regions": e["regions"], "absent": e["absent"]}))
    out.append(E("era_anachronism_rules", "era", "Anachronism rules: a checklist of items and their earliest dates",
                 f"{len(ANACHRONISMS)} rules that flag items appearing too early for a claimed period.",
                 [f"{a['label']}: earliest about {_yr(a['default'])} (default). {a['note']}" for a in ANACHRONISMS],
                 ("anachronism", "plausibility", "checklist", "potato", "tomato", "paper", "coins"), (), "fact", {"count": len(ANACHRONISMS)}))
    out.append(E("era_population", "era", "World population through history", "Estimated human population from 10,000 BCE to 2022, with milestones.",
                 [f"{_yr(y)}: about {lo:,}-{hi:,} million" if lo != hi else f"{_yr(y)}: about {lo:,} million" for y, lo, hi in POPULATION] + [POP_NOTES],
                 ("population", "souls", "numbers", "growth"), ("UN 1999; McEvedy & Jones 1978; HYDE; PRB 2022",), "fact", {"table": POPULATION}))
    return out


def _yr(y: int) -> str:
    return f"{abs(y)} BCE" if y < 0 else f"{y} CE"
