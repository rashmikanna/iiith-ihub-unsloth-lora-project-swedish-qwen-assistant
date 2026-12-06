# Fine-Tuning Qwen2.5-7B for Swedish: Base vs. Instruct

The same Swedish LoRA adapter, trained with 4-bit QLoRA on a single free-tier T4 GPU, applied to both the base and the instruction-tuned version of `Qwen2.5-7B`. Evaluated on objective Swedish maths problems and, blind, on open-ended Swedish prompts.

## Why Swedish?

I'm heading to Sweden for my studies, so I wanted an assistant that handles Swedish the way people actually write it. Swedish is also a useful test case. With around 10 million speakers, it makes up a tiny share of the pretraining data of a model like Qwen2.5, which is dominated by Chinese and English. That makes it a good place to ask whether a small, cheap adapter can noticeably improve a model's Swedish, and what that costs in other skills such as reasoning. It also has a large, openly available instruction dataset to train on.

## Key results

- **Base+LoRA validation loss:** 0.878 → 0.727 (**17.2% lower**) on 1,000 held-out examples.
- **Instruct+LoRA validation loss:** 0.970 → 0.730 (**24.8% lower**) on 1,000 held-out examples.
- **Reasoning** (20 Swedish maths problems correct): Base 16/20 · Base+LoRA 16/20 · Instruct 19/20 · Instruct+LoRA 18/20.

## Systems compared

| System | What it is | Prompt format |
| :--- | :--- | :--- |
| Base | `Qwen2.5-7B`, pretrained only | Swedish Alpaca template |
| Base+LoRA | Base + the Swedish adapter trained here | Swedish Alpaca template |
| Instruct | `Qwen2.5-7B-Instruct` | Qwen chat template |
| Instruct+LoRA | Instruct + the Swedish adapter trained here | Qwen chat template |

## Approach

| Setting | Value |
| :--- | :--- |
| Data | `nicher92/magpie_llama70b_200k_filtered_swedish`: shuffled 20,000-row subset, 5% held out for validation (same split for both runs) |
| Method | QLoRA on 4-bit weights, r=16, α=32, all attention + MLP projections (40,370,176 trainable parameters) |
| Training budget | 300 steps × effective batch 8 ≈ 2,400 examples per run (13% of one epoch) |
| Loss | Response tokens only (prompt masked, verified in the notebook) |
| Optimiser | AdamW 8-bit, LR 0.0002, linear schedule, 5 warm-up steps |
| Decoding | Greedy, repetition penalty 1.1, identical for all systems |
| Framework | Unsloth + TRL `SFTTrainer` |

## Training

![Training and validation loss](results/loss_curves.png)

| Run | Val loss before | Val loss after | Change | Training time | Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base+LoRA | 0.878 | 0.727 | −17.2% | not recorded | 8.77 GB |
| Instruct+LoRA | 0.970 | 0.730 | −24.8% | not recorded | 10.42 GB |

Both runs on one Tesla T4. The two models use different prompt formats, so each run's loss is best read against its own starting point.

## Reasoning

20 short Swedish maths word problems with known answers (arithmetic, percentages, simple equations, unit conversion, trick questions). The final number in each answer is checked automatically; see `results/math_results.csv` for every answer.

![Reasoning accuracy](results/reasoning_accuracy.png)

| System | Correct | Accuracy |
| :--- | ---: | ---: |
| Base | 16/20 | 80% |
| Base+LoRA | 16/20 | 80% |
| Instruct | 19/20 | 95% |
| Instruct+LoRA | 18/20 | 90% |

## Open-ended Swedish prompts (blind)

All four systems answered the same 12 prompts (instructions, colloquial requests, creative writing, reasoning). Answers were shuffled and labelled, then scored blind by an LLM judge on fluency, grammar, idiomaticity and helpfulness (1–5).

*Judge scores not added yet.*

![Answer length](results/answer_length.png)

<details><summary><b>Every prompt and all answers (click to expand)</b></summary>

#### 1. [Instruction] Förklara skillnaden mellan väder och klimat för en tioåring.

**Base**

> Väder är det vänstera av de två, det är allt det som händer i dag, såsom regn eller sol. Klimat är det högera av de två, det är allt det som händer i hela vår eartid, såsom hur mycket regn vi har varje år eller hur varmt det blir.

**Base+LoRA**

> Hej! Jag förklarar det så att du kan förstå:
> 
> Väder och klimat är två olika saker, men de är också kopplade till varandra. Låt mig förklara:
> 
> **Väder**: Det är allt om vad som händer med luften i en viss stund eller dag. Till exempel: "Idag är det soligt och varmt" eller "I morgon regnar det". Väder beror på faktorer som temperaturen, luftfuktigheten, vindstyrkan och skyer. Det kan variera mycket från en dag till den andra.
> 
> **Klimat**: Det är allt om longsiktiga mönster och tendenser i väderen över lång tid. Till exempel: "Här i Sverige har vi ett kallt och nattligt klimat" eller "I Sahara-dalen är klimatet varmt och trotsigt". Klimat beror på faktorer som latitud (hur nära eller fjärran man ligger från ekvatorn), höjd, närmskonditioner och oceanflöden. Det kan vara mer konstante än väder, eftersom det tar lång tid för klimatförändringar att skicka sig igenom.
> 
> Så, för att sammanfatta: Väder är allt om vad som händer med luften i en viss stund, medan klimat är allt om längre termiska mönster och tendenser. Hoppas det hjälper!

**Instruct**

> Naturvettare! Det är ett bra fråga att ställa. Låt mig förklara skillnaden på ett enkelt sätt:
> 
> Väder och klimat är båda omgivningar runt oss, men de fungerar på olika sätt.
> 
> **Väder**:
> - Är vad du ser utomhus just nu.
> - Beror på snabbt förändringar i lufttemperaturen, vädret (regn/sol) och vindstyrka.
> - Kan variera mycket inom kort tid - till exempel från solig dag till regnigt.
> - Vi kan se det med våra egna ögon och händelsen är här och nu.
> 
> **Klimat**:
> - Är långsiktig trend eller genomsnittliga förhållanden.
> - Beror på längre termindrag av temperaturen, regnmängd och andelen soliga dagar.
> - Ändras långsamt över många år eller generationer.
> - Vi kan inte se det direkt, men vi kan mätta och räkna ut det genom att samla data över många år.
> 
> Så, om du skulle gå ut på gatan, så ser du just nu väderet. Men om du skulle ta en tur runt din skola och notera vilket väder som vanligt sett finns där, då skulle du kunna säga något om klimatet i ditt område.
> 
> Hoppas detta hjälper dig att förstå skillnaden!

**Instruct+LoRA**

> Hej! Jag är glad att hjälpa dig förstå skillnaden mellan väder och klimat!
> 
> Väder och klimat är två olika saker som beskriver atmosfären runt omkring oss på jorden.
> 
> **Väder**: Detta är det allvarliga och regelbundna föremål som vi ser utomhus varje dag. Väder kan bestå av vädret (sol, moln, regn), lufttemperatur, vind, nederbörd och andra faktorer. Väder beror på kortfristiga förändringar i atmosfären, såsom en dag eller en vecka. Till exempel kan det vara soligt och varmt en dag, men den nästa dagen kan det bli regnigt och kallt.
> 
> **Klimat**: Detta är långsiktiga mönster i väder som upphittas över många år eller till och med hundra år. Klimat beskriver hur atmosfären fungerar i ett visst område under en längre tid. Till exempel kan en plats ha ett mildt klimat med höga temperaturer och mycket sol, medan annan plats har ett kallt klimat med låga temperaturer och mycket snö.
> 
> Så, för att sammanfatta: Väder är de kortfristiga förändringarna i atmosfären, medan klimat är de långsiktiga mönstren i väder som upphittas över en längre tid. Hoppas det hjälper!

#### 2. [Instruction] Ge mig tre tips för att sova bättre på natten.

**Base**

> 1. **Skapa en regelbundet dagtid**: Försök att gå till säng och uppstå samma tid varje dag, även på helger. Denna konsekvens kan hjälpa din kropp att synka in i en rytm.
> 2. **Bli aktiv under dagen**: Rörelse är viktig för att du ska sova bra. Gå ut och röra dig under dagen, vilket kommer att hjälpa dig att sova bättre nattens ögonblick.
> 3. **Lämna ditt rum mörkt och tyst**: Mörker och stillhet hjälper till att din kropp förstår att det är tid att sova. Använd ett ljudmaskin eller ett öga för att minska ljuset i rummet.

**Base+LoRA**

> Här är tre tips för att sova bättre på natten:
> 
> 1. **Skapa en avslappnande rutin**: Försök att gå i säng och stanna upp vid samma tid varje dag, även på helger. Detta hjälper kroppen att reglera sin biologiska urmåttare och göra det lättare att sova inom rätt tidsram.
> 2. **Undvik stimulerande aktiviteter innan sänggången**: Undvik att använda datorer, mobiltelefoner eller TV-fönster innan du går i säng. Dessa aktiviteter kan öka din stress- och ångestnivå, vilket kan göra det svårare att sova. Istället försök att läsa en bok, lyssna på musik eller meditera för att avslappna.
> 3. **Skapa en avslappnande miljö**: Se till att din sängrum är mörk, tyst och kall. Använd tunga järnvägsfönster eller solblinds om du bor i en stadskonstnad. Du kan också prova att använda en sömnmaskin eller ljudmaskin för att skapa en mer avslappnande atmosfär.
> 
> Genom att följa dessa tips kan du öka chanserna att sova bättre på natten och få den sömn du behöver för att vara väckd och fysiskt och mentalt frisk under dagen.

**Instruct**

> Svårigheter med att sova kan påverka både din hälsa och produktivitet. Här är tre tips som kan hjälpa dig att sova bättre:
> 
> 1. **Skapa en vänlig sömnlighetsskyla**: För att förbättra kvaliteten på ditt sömn, bör du skapa en miljö som stimulerar sömn. Detta innebär att hålla rummet mörkt, tystt och lättvarmt. Använd ett däck eller ögonband om det behövs för att skydda mot ljuset. Du kan också använda lydande musik eller white noise-maskiner för att minska storlekerna i rummet.
> 
> 2. **Övriga vanor före sömn**: Överväg att ändra de aktiviteter du gör innan du går till säng. Undvik att använda elektroniska enheter såsom telefoner, tabletter eller datorer nära sängtid då skynken från dessa enheter kan avskräcka din sömn. Istället kan du försöka läsa en bok, göra milda utrustningar eller lyda musik för att hjälpa dig att relaxa.
> 
> 3. **Reglera din dagliga rutin**: Regulär daglig rutin kan hjälpa till att regula din interne biologiska klocka och förbättra kvaliteten på ditt sömn. Försök att gå tosamt samma tid varje dag, även på helger. Detta hjälper till att justera din body clock och kan förbättra din evens sömn. Undvik att sova mer än 30 minuter över din vanliga tid eftersom detta kan leda till att du blir mindre trött och har svårigheter att sova.
> 
> Genom att följa dessa tips kan du förbättra din sömnkvalitet och uppmuntra din hela kropp att fungera på bästa sätt under dagen.

**Instruct+LoRA**

> Här är tre tips för att sova bättre på natten:
> 
> 1. **Skapa en avslappnande rutin**: Försök att gå till säng samma tid varje dag, även på helger och i helg. Detta hjälper din kropp att anpassa sig till ett regelbundet sömnpatron. Innan du går till säng kan du prova att göra något avslappnande aktivitet som läsning, meditation eller värmeuppvärmning. Undvik att använda elektroniska enheter med skärmar innan du går till säng, eftersom ljus från skärmar kan störa din sömnskönhet.
> 2. **Skapa en avslappnande miljö**: Se till att ditt rum är mörkt, tyst och frisk. Du kan använda ett sömnmaskin eller ögonband för att blockera ut ljus. Använd också en matras och täcke som är bekväma och passar dig. Om du har problem med brus eller ljud kan du prova att använda lyssnare med avslappnande musik eller ljudscenarier.
> 3. **Undvik stimulerande ätande och träningsföretag**: Undvik att äta stora måltider eller konsumera stimulerande äteri, såsom kaffe eller te, nära sängtid. Träningsföretag kan också stimulera din kropp och göra det svårt att sova. Om du behöver träna, försök att göra det minst 4-6 timmar innan du går till säng.
> 
> Genom att följa dessa tips kan du förbättra din sömnskönhet och uppmuntra din kropp att få den återhämtning och energi som den behöver för att vara väckad och fysiskt och mentalt stark under dagen.

#### 3. [Instruction] Sammanfatta i tre meningar vad allemansrätten innebär.

**Base**

> Allmän rätt är en grundläggande princip som garanterar alla människor lika och oavsett deras etniska, religiösa eller politiska bakgrund. Den innebär att varje person har rätt till respekt och skydd av lagstiftningen, samt att de kan delta aktivt i samhället utan att bli diskriminerade eller utsatt för överträdelse av sina rättigheter.

**Base+LoRA**

> Allemansrätten innebär att alla människor har rätt till att vara och gå på allmänna plats, såsom vägar, torpor och andra offentliga områden, utan att behöva ha specifik tillstånd eller uteslutning från den ägande. Detta inkluderar också rättigheter som att se, lyssna, tala och skapa kreativitet på dessa platser, men inte att göra något som kan skada eller förstöra dem. Allemansrätten är en grundläggande princip inom mänskliga rättigheter och syftar till att skydda och respektera de allmänna områdets användning av alla människor.

**Instruct**

> Allmännsrätten innebär att varje person har rätt att komma och förta sig frit på offentliga platser som parker, vägar, torpor och andra liknande områden, utan att riskera att bli uteblivna eller utsatt för våld eller pressning från någon sida. Detta inkluderar också att alla personer ska behandlas lika under allmännsrätten. Dessutom ger den folket frihet att uttrycka sig och samverka på dessa platser utan att bli hinderade av någon. Allmännsrätten är en grundläggande rättighet som skyddas av många nationella lagstiftningar och internationella konventioner.

**Instruct+LoRA**

> Allmännsrätt är en grundläggande rättighet som tillhör alla människor oavsett deras ålder, kön, etnisk bakgrund, religion eller social status. Den innebär att varje person har rätt att vara behandlad med respekt och att ha sina rättigheter skyddade av samhället. Allmännsrätt är en viktig del av den internationella mänskliga rättens system och syftar till att säkerställa att alla människor kan leva i frihet, trygghet och välbefinnande.

#### 4. [Colloquial] Vad tycker du är det bästa sättet att fika på en vanlig vardag?

**Base**

> Jag tror att det bästa sättet att fika på en vanlig vardag är att ta en kaffepaus med någon vän eller familjemedlem i en gemensam rumskonversation om olika intressen och händelser. Det kan också vara bra att ta en liten promenad eller göra en aktivitet tillsammans, såsom spela kort eller leka en brettspel.

**Base+LoRA**

> Det bästa sättet att fika på en vanlig vardag beror ofta på personliga preferenser och situationen, men här är några allmänna råd:
> 
> 1. **Kvalitetstid**: Fika med familjemedlemmar eller vänner i en tyst och lugn miljö där ni kan prata och njuta av varandra sin company.
> 2. **Fika på balkongen eller yttre platsen**: Om det är möjligt, fika utomhus för att njuta av naturens skönhet och få en liten öppning från vardagsrummet.
> 3. **Lunchpaket eller lunchbox**: Packa en lunchbox med din favoritmat och ta den till arbetsplatsen eller hemma för en snabb och smakrik lunch.
> 4. **Kaffe eller te på morgonen**: Boka in tidigt på morgonen för en kopp kaffe eller te och en lång och lugn början på dagen.
> 5. **Fika med en bok eller film**: Fika med en bra bok eller film och njut av den tid du har för dig själv.
> 6. **Fika med en hobby**: Fika med en hobby som du älskar, som att spela musik, teckna eller skriva.
> 7. **Fika med en god måltid**: Fika med en god måltid, som en stor middag eller en festlig mat, och njut av den tid du har för dig själv.
> 
> Kom ihåg att det viktigaste är att fika på ett sätt som gör dig glada och lycklig!

**Instruct**

> Som en AI hjälper jag att föreslå idéer baserat på vad andra ofta tycker. För många personer kan det vara ett bra sätt att fika på en vanlig vardag att ta sig till en kafé eller café och välja några smakar av te eller kaffe, samtidigt som man tittar på tidning eller läser e-post. Men det beroende på individuella preferenser och omgivningar. Andra gärna väljer att fika hemma med vänner eller familj med godkänt te, kakor och goda samtalsämnen. Vissa kanske prefere att fika genom att ta sig ut i naturen med en kopp kaffe och en bok. Det viktigaste är att du hittar en miljö där du känner dig komfortabel och kan njuta av tiden. Vad tycker du om att göra för att fika?

**Instruct+LoRA**

> Det bästa sättet att fika på en vanlig vardag beror på personliga preferenser och omständigheter. Här är några idéer som kan fungera bra:
> 
> 1. **Hemfika**: Fika hemma med kaffé eller te, en god bok och kanske en liten tidning. Det kan vara ett trevligt och avkopplande alternativ.
> 2. **Kafé eller resturant**: Gå till ett kafé eller resturant för en fikapaus. Du kan välja mellan olika stilar, från traditionella café till moderna och avantgardistiska.
> 3. **Fika i naturen**: Om du har möjlighet, gå ut i naturen och fika under en träd eller vid en vattenkälla. Det kan vara en trevlig och frisktödande upplevelse.
> 4. **Fika med vänner eller familj**: Boka en fikapaus med vänner eller familj och diskutera allt under en koppar. Det kan vara en trevlig och sociala upplevelse.
> 5. **Fika med en hobby**: Fika med en hobby som läser, måler eller skriver. Det kan vara en trevlig och produktiv upplevelse.
> 
> Det viktigaste är att hitta ett sätt att fika som passar dig och din situation. Det kan också vara bra att variera dina fikuprisar regelbundet för att hålla det intressant och nyttigt.

#### 5. [Colloquial] Kan du hjälpa mig att skriva ett kort, vänligt mejl till min chef där jag ber om en ledig dag?

**Base**

> Hej [Namn på din chef],
> 
> Jag hoppas att du har en bra vecka! Jag skulle vilja be dig om en ledig dag den 15:e februari eftersom jag behöver gå till läkaren och det är viktigt för min hälsa. Om det fungerar för dig, skulle jag verkligen apprätta att ha en ledig dag den dagen.
> 
> Tack för ditt intresse!
> 
> Med vänliga hälsningar,
> [Namn]

**Base+LoRA**

> Jag kan hjälpa dig med det! Här är ett exempel på hur du kan skriva ett kort och vänligt mejl till din chef för att be om en ledig dag:
> 
> Hej [Chefens namn],
> 
> Jag hoppas att allt går bra! Jag vill tala med dig om något som är viktigt för mig. Jag skulle vilja ta en ledig dag den [datum] för att [säkerställa/överväga/...]. Detta är grundat på [grundläggande anledning, exempelvis personlig sak, hälsosaker, etc.].
> 
> Jag har försökt att planera mitt liv så att jag inte kommer att behöva ta en ledig dag under denna vecka, men jag tror att det är bättre att vara säker än tydlig. Om du behöver mer information eller diskussionerar detta med mig, är jag redo att göra det.
> 
> Tack för din förståelse och stöd!
> 
> Med vänliga hälsningar,
> [Ditt namn]
> 
> Detta mejl försöker att vara kort, direkt och respektfull. Du kan anpassa det efter dina egna behov och situationen. Lycka till!

**Instruct**

> Självklart! Här är ett förslag på hur du kan skriva ett kort och vänligt mejl till din chef för att begära en ledig dag:
> 
> ---
> 
> **Datum:** [Fyll i datum]
> 
> **Från:** [Ditt namn]  
> **Till:** [Namnet på din chef]  
> **Ämne:** Begäran om ledig dag
> 
> Hej [Namn på din chef],
> 
> Hoppas detta mejl når er väl. Jag skulle vilja be om ert goda antagande och begära en ledig dag den [ange datum]. Detta är för [ange varför du behöver den lediga dagen, t.ex. personalansvar, personliga anledningar, etc.].
> 
> Jag vill se till att allt blir klart innan jag lämnar och kommer färdig med alla mina uppgifter tidigt idag så att det inte påverkar teamet negativt. Om ni behöver några saker från mig eller om ni vill prata mer om detta, är jag gärna tillgänglig.
> 
> Tack för era insatser och er stöd under mitt arbete här. Jag ser fram emot att återvända till jobbet.
> 
> Med vänliga hälsningar,
> 
> [Ditt namn]
> 
> ---
> 
> Detta är ett exempel som du kan justera efter dina egna behov och situationer. Håll korta men vara tydlig och respektfull i din begäran.

**Instruct+LoRA**

> Jag kan hjälpa dig med det! Här är ett exempel på hur du kan skriva ett kort, vänligt mejl till din chef för att begära en ledig dag:
> 
> Hej [Namn på din chef],
> 
> Jag hoppas allt går bra hos er!
> 
> Jag vill tala med er om en ledig dag som jag behöver den 25:e februari. Jag har haft några personliga saker som kräver min uppmärksamhet och jag tror att en ledig dag kommer att vara bäst för mig och mina kollegor.
> 
> Jag vill också säga att jag är redo att komma tillbaka och arbeta fullt ut när jag kommer tillbaka. Jag är glad över att kunna bidra till teamet igen.
> 
> Tack för er förståelse och stöd.
> 
> Med vänliga hälsningar,
> [Ditt namn]
> 
> Detta är bara ett exempel, men du kan anpassa texten efter dina egna behov och situationer. Lycka till!

#### 6. [Colloquial] Min kompis har flyttat till Umeå och jag saknar henne. Har du några tips på hur vi kan hålla kontakten?

**Base**

> Hej! Jag tycker det är super att du vill hålla kontakten med din kompis i Umeå. Här är några tips:
> 
> 1. **Sociala Medier**: Använd sociala medier såsom Facebook, Instagram eller Twitter för att dela uppdrag, bilder och videor från varandra.
> 2. **Skicka SMS**: Skicka regelbundna SMS eller WhatsApp-meddelanden för att fråga hur de går till väga och visa intresse.
> 3. **Videochats**: Använd videochats såsom Skype eller Zoom för att ha samtal och se varandra live.
> 4. **Brev**: Skicka brev via posten eller e-post för att skriva längre texter och ge mer detaljerade berättelser om varandra.
> 5. **Samtala**: Ring varandra regelbundet och prata om allt – från dagens händelser till minnesmärken från tiden ni bodde ihop.
> 6. **Hitta aktiviteter**: Hitta gemensamma intressen och planera aktiviteter som ni kan delta i tillsammans, t.ex. film, musik eller sport.
> 7. **Visa upp dig**: Visa upp dig i olika sammanhang, t.ex. på sociala medier eller vid möten med andra vänner, så att ni kan träffa varandra igen.
> 
> Lämna gärna ett svar om vilket av dessa tips du tycker är mest intressant eller användbart!

**Base+LoRA**

> Det låter som att du känner dig lite ensam efter din kompisens flyttning till Umeå! Här är några tips på hur ni kan hålla kontakten:
> 
> 1. **Sociala medier**: Använd sociala medier som Facebook, Instagram eller Twitter för att dela upplevelser, bilder och videor från varandra. Detta kan hjälpa er att känna dig närmare än när ni inte är i samma plats.
> 2. **Skapa en gruppchat**: Skapa en gruppskärm eller en WhatsApp-grupp för att kunna prata, dela idéer och planera möten. Detta kan vara en bra plats att diskutera allt från dagliga händelser till större ämnen.
> 3. **Planera online-möten**: Planera regelbundna online-möten, såsom zoom-meetings eller Skype-sessions, för att kunna prata och se varandra. Detta kan hjälpa er att känna er närmare och hålla kontakten.
> 4. **Skriv brev eller skicka post**: Om ni vill ha mer traditionell kontakt, kan ni skriva brev eller skicka post till varandra. Detta kan vara en bra sätt att visa er kärlek och engagemang.
> 5. **Planera resor**: Planera resor till varandras stad eller hemort. Detta kan vara en bra chans att träffa varandra personligt och uppleva nya platser tillsammans.
> 6. **Delar intressen**: Dela era intressen och hobbyer via sociala medier eller e-post. Detta kan hjälpa er att hitta gemensamma ämnen att prata om och hålla kontakten.
> 7. **Använd gamla minnesbilder**: Läs igenom gamla minnesbilder och eventuella gemensamma erfarenheter. Detta kan hjälpa er att känna er närmare och hålla kontakten.
> 8. **Prata om dina livshändelser**: Prata om dina livshändelser, som jobb, studier eller personliga utmaningar. Detta kan hjälpa er att känna er närmare och hålla kontak

**Instruct**

> Det är tydligt att du känner en stark vänlig bindning till din kompis och vill hålla kontakten även efter att hon flyttat till Umeå. Här är några sätt att underhålla kontakter:
> 
> 1. **Sociala Medier**: Använd Facebook, Instagram eller andra sociala medier för att dela livet ditt och din kompis. Detta ger er möjlighet att se varandra i dagens tid.
> 
> 2. **Videochatt**: Använd videochattappar som Skype, Zoom eller FaceTime för att ha regelbundna samtal. Det hjälper till att mäta avståndet och gör det mer personligt än endast ett telefonrum.
> 
> 3. **Skicka post**: Skicka snabba notiser eller kort via post. Det kan vara roligt att vänta på att få ett nytt brev eller ett kort från din kompis.
> 
> 4. **Planera besök**: Planera besök hennes nya hemstaden när du kan. Även om det kan ta tid att planera, är detta en bra sätt att uppmuntra er vänship.
> 
> 5. **Samtalsgrupper**: Om ni delar intressen kan det vara kul att delta i gruppsamtal genom apper som WhatsApp eller Telegram där ni kan diskutera olika ämnen.
> 
> 6. **Regelbundna telefonrutor**: Planera regelbundna telefonrutor varje vecka eller månad. Det hjälper till att mäta tiden och ge er något att blicka fram emot.
> 
> 7. **Aktiviteter**: Dela aktiviteter som ni kan göra tillsammans, t.ex. läsa samma bok, se samma film eller lyssna på samma musikalbum. Ni kan diskutera dessa sammanhang senare.
> 
> 8. **Fotografier**: Ta och dela fotografier från dina dagar. Dessa kan vara en bra minne av varandra och de platser du har besökt.
> 
> 9. **Skriva brev**: Tro på den gamla traditionen! Skriv brev till varandra och dela tankar och minnen.
> 
> 10. **Hjälp vid behov**: Om din kompis behöver hjälp med något

**Instruct+LoRA**

> Det är vanligt att känna sig svalnär när en vän eller familjemedlem flyttar till ett annat ort. Här är några tips som kan hjälpa er att hålla kontakten:
> 
> 1. **Regelbundna videochattningar**: Använd videokall för att kunna se varandra i ansikte. Detta kan vara en bra möjlighet att prata om allt från dagens händelser till de mest personliga saker.
> 2. **Skicka meddelanden**: Skicka regelbundna meddelanden via SMS, WhatsApp eller Facebook Messenger för att uppdatera varandra om vad som händer i era liv.
> 3. **Skriv brev**: Skriv brev till varandra och skicka dem genom posten. Detta kan vara en trevlig sätt att dela tankarna och minnen.
> 4. **Planera besök**: Planera besök till varandras ort så ofta som möjligt. Detta kan vara en bra chans att träffa varandra i person och uppmuntra varandra.
> 5. **Använd sociala medier**: Använd sociala medier som Facebook, Instagram eller Twitter för att dela upplevelser, bilder och videor med varandra.
> 6. **Läs böcker eller titta på TV-serier samtidigt**: Läs samma bok eller titta på samma TV-serie samtidigt och diskutera den efteråt. Detta kan vara en bra möjlighet att ha gemensamma intressen och diskussioner.
> 7. **Spela spel online**: Spela spel online tillsammans, som Minecraft eller Fortnite, för att ha en gemensam aktivitet.
> 8. **Håll regelbundna telefonringer**: Ring varandra regelbundet för att prata och uppdatera varandra om vad som händer i era liv.
> 9. **Använd instant-messaging-appar**: Använd instant-messaging-appar som Skype eller Viber för att ha snabba och enkla samtal.
> 10. **Var flexibel och öppen**: Var flexibel och öppen för nya idéer och möjligheter för att hålla kontakten. Om något inte fungerar, fö

#### 7. [Creative] Skriv en kort, stämningsfull beskrivning av en vinterkväll i en svensk skog.

**Base**

> En vinterkväll i en svensk skog är en tyst och mystisk miljö. Detta är en tid då naturen tar paus och låter sig blanda med den mörka natten. Långt borta kan man höra det ljudet av snön som faller från taket på träden, och de svarta trädskinnarna ser ut att glimma i ljuset av månen. I denna stilla miljö kan man hela tiden hitta nya saker att se och lyssna till, såsom fåglar som sjunger eller djur som rör sig i skogen.

**Base+LoRA**

> I den stilla skogen låg mörker som en död hand, och endast svag ljus från månen och stjärnorna strålade genom trädens lösa blad. Vinden skrek i träden, men det var en kall, stilla storm som inte rörde sig på jorden. En snöflugel flög över en nära väg, och en fågel sjöng en lång, lång ton i fjärran. Det var en vinterkväll i en svensk skog, där naturen sov i sin tystnad och lugnet.

**Instruct**

> I den stilla skogen under en vinterkväll, där mörkret täcker jorden som ett dämpande mull, låter vinden sussa genom de snöbeläckade trädtrunkna med en tysthet som är nästan förvirrande. Lyktglanset från det fåra månen strålar genom löshopen, skapande silhouetter av träd och rovdjur som rör sig i mörkret. Snön ligger tätt fast, glittrande och stilla under hela skogsområdet, som om den har tagit andan efter en langa resa från himmelen. I bakgrunden hörs ett svagt, men regelbundet brus, som är skapat av vinden som drar genom träden, och ibland ett plask när en snöflinga smärtsamt träffar en ögonblicks uppmärksamhet. Detta är en vinterkväll i en svensk skog - ett ställe där tystnad och stillhet regerar, och varje lycka eller fara kan vara dold i det mörka skogsmassan.

**Instruct+LoRA**

> En vinterkväll i en svensk skog är en tyst och frigivande upplevelse. Solen har gått ned bakom horisonten, och det första som man hör är den långa, klara nattens stilla rörelser. Skogen är täckt av ett mottagligt snömantel, som glittrar under månen och solens sista strålar.
> 
> Ljudet från naturen är minimalt, men det finns fortfarande en känsla av liv i skogen. Trädens blad är dolda under en djup, vit yta, och de enda ljuden som kan höras är de svaga, skrikande fåglarna och de smala, skrämmande skridandena på isen.
> 
> Det är en kall, men också en lugn atmosfär, där man känner sig borta från allt annat. Skogen är en plats för reflektering och meditation, där man kan lyssna på sin egen hjärtsljud och ta en paus från den moderna verlden.
> 
> I det här ögonblicket är skogen en plats för stillhet och lugn, där man kan njuta av naturens vackra skönheter och känna sig en del av den stora, mystiska världen som finns ute i skogen.

#### 8. [Creative] Hitta på en kort gåta på svenska, med svar.

**Base**

> Vad är det som alltid kommer först men aldrig går till sist?

**Base+LoRA**

> Gåtan: Vad är det enda ordet i svenska som börjar och slutar med samma bokstav?
> 
> Svaret: "Ångest"

**Instruct**

> Självklart! Här är en kort gata i svenska:
> 
> **Gåtan:**  
> Vad kan du läsa men inte höra?
> 
> **Svaret:**  
> En bok.
> 
> Detta fungerar eftersom du kan läsa ord och text i en bok, men du kan inte höra dem som ljud.

**Instruct+LoRA**

> Gåtan: Vad är det enda ordet i svenska som börjar och slutar med samma bokstav?
> 
> Svaret: "Kakor"

#### 9. [Creative] Skriv en kort dikt på fyra rader om midsommar.

**Base**

> Midsommaren är här, ljuset strålar
> I skogen och i vatten
> Flickorna dansar med sina herrar,
> Under blommor och under stjärnor.
> Ljuset strålar

**Base+LoRA**

> Midsommar, solen stiger högt,
> Ljus och liv i världens hjärta.
> Blommor blommar, musik skallas,
> Hopp och glädje i alla hårda hjärtan.

**Instruct**

> Midsommarnatts ljus strålar,
> I skogen dansar vilda blåster.
> Nattens mystik fyller luften,
> Som solen återkommer i glister.

**Instruct+LoRA**

> Midsommarnatten, ljus och värme,
> Blommor blommar i nattens lugn.
> Fyrar skjutsar, musik spelas,
> Hoppet och glädje är allt som finns.

#### 10. [Reasoning] Om ett tåg lämnar Stockholm klockan 09:00 och en bil lämnar Göteborg klockan 10:00, vem hinner troligen fram till Malmö först? Resonera kring svaret.

**Base**

> I det här fallet är det svår att säga exakt vilket transportmedel som kommer fram till Malmö först eftersom vi inte har information om viktiga faktorer som hastighet, trafik, väder och andra oberoende variabler. Men genom att göra några antaganden kan vi försöka skatta hur lång tid det tar för varje transportmedel att resa från sin startplats till Malmö.
> 
> Tåget börjar med en förfallna avstånd mellan Stockholm och Malmö på ungefär 450 km. Om vi antar att tåget avgår vid 09:00 och fortsätter med en snabbhet på 80 km/t (vilket är en vanlig tåghastighet), så kommer det att ta tåget ungefär 5 timmar att komma fram till Malmö. Det betyder att tåget kommer fram till Malmö klockan 14:00.
> 
> Bilen börjar med en förfallna avstånd mellan Göteborg och Malmö på ungefär 270 km. Om vi antar att bilen avgår vid 10:00 och fortsätter med en snabbhet på 120 km/t (vilket är en hög bilhastighet), så kommer det att ta bilen ungefär 2 timmar att komma fram till Malmö. Det betyder att bilen kommer fram till Malmö klockan 12:00.
> 
> Genom dessa antaganden kan vi se att bilen hinner fram till Malmö först, eftersom den tar mindre tid än tåget. Men detta är bara en approximation baserad på vissa antaganden och det är möjligt att olika faktorer kan påverka resan i praktiken.

**Base+LoRA**

> För att lösa detta problem behöver vi veta avståndet mellan Stockholm och Malmö, samt avståndet mellan Göteborg och Malmö. Men eftersom det inte ges några specifika avstånd i frågan, kan jag bara ge en allmän analys baserad på vanliga resor med tåg och bil.
> 
> Tåget från Stockholm till Malmö tar vanligtvis cirka 2 timmar, vilket innebär att det skulle vara möjligt för tåget att anlända i Malmö klockan 11:00 (om det inte tar längre tid på vägen). Bilen från Göteborg till Malmö tar vanligtvis cirka 3-4 timmar, beroende på trafik och väderförhållanden, vilket innebär att den kanske kommer in i Malmö klockan 14:00 eller 15:00.
> 
> Med denna information kan man resonera så här:
> 
> * Tåget från Stockholm har en fördel med att det är snabbare än bilen, men det måste också ta sig ut ur staden och genom skogar och berg, vilket kan göra resan långsammare.
> * Bilen från Göteborg har en fördel med att den redan är nära destinationen, men den måste också passera genom stadskällorna och möta trafik och förhindrade.
> 
> Sammanfattningsvis verkar det som att tåget från Stockholm har en relativt stor chans att hitta fram till Malmö först, om det inte tar mycket längre tid på vägen. Men det är viktigt att notera att det finns många faktorer som kan påverka resan, såsom trafik, väder och reserveringar.

**Instruct**

> Att avgöra vilken transportmedel som hinner till Malmö först beror på flera faktorer, inklusive hastigheten av både tåget och bilen, distansen mellan de två städer samt eventuella pauspunkter eller hinder.
> 
> ### Fakta:
> - Tåget börjar sin resa från Stockholm klockan 09:00.
> - Bilen börjar sin resa från Göteborg klockan 10:00.
> - Målplats är Malmö.
> 
> ### Analys:
> 
> #### 1. Hastighet:
> - **Tåg**: Tåg i Sverige har vanligtvis höga snitthastigheter, men exakt hur långt den specifika tågen färdas per timme kan variera. För att skatta, antag att tåget färdas med en snitthastighet på cirka 150 km/t (detta är en approximation).
>   
> - **Bil**: Bilar i Sverige har också höga snitthastigheter, men det kan vara mindre än tågets på grund av trafik och vägar. Antag att bilen färdas med en snitthastighet på cirka 120 km/t (också en approximation).
> 
> #### 2. Distans:
> - **Stockholm - Malmö**: Circa 430 km.
> - **Göteborg - Malmö**: Circa 280 km.
> 
> #### 3. Tidskalkyl:
> - **Tåget**:
>   - Klockan 09:00 från Stockholm.
>   - Med en snitthastighet på 150 km/t, tar tåget cirka 2.87 timmar att nå Malmö (430 km / 150 km/t = 2.87 timmar).
>   - Dvs. tåget kommer till Malmö klockan cirka 11:47.
> 
> - **Bilen**:
>   - Klockan 10:00 från Göteborg.
>   - Med en snitthastighet på 120 km/t, tar bilen cirka 2.33 timmar att nå Malmö (280 km / 120 km/t = 2.33 timmar

**Instruct+LoRA**

> För att avgöra vilken transportmedel som hinner fram till Malmö först måste vi jämföra hastigheterna på tåget och bilen.
> 
> Tåget:
> - Tågen lämnar Stockholm klockan 09:00.
> - Tågets snabbast hastighet är cirka 250 km/t (detta är en approximation, eftersom tågkanalen kan ha olika hastigheter).
> - Avståndet från Stockholm till Malmö är cirka 430 km.
> 
> Bilen:
> - Bilen lämnar Göteborg klockan 10:00.
> - Bilens snabbast hastighet är cirka 100-120 km/t (detta beror på vägförhållanden, trafik etc.).
> - Avståndet från Göteborg till Malmö är cirka 460 km.
> 
> Nu ska vi jämföra tiderna:
> 
> Tåget:
> - Tåget tar cirka 430 km / 250 km/t = 1,7 timmar att resa från Stockholm till Malmö.
> - Det betyder att tåget kommer till Malmö klockan 09:00 + 1,7 timmar = cirka 10:42.
> 
> Bilen:
> - Bilen tar cirka 460 km / 100 km/t = 4,6 timmar att resa från Göteborg till Malmö.
> - Det betyder att bilen kommer till Malmö klockan 10:00 + 4,6 timmar = cirka 14:30.
> 
> Sammanfattningsvis ser det ut så här:
> - Tåget kommer till Malmö klockan 10:42.
> - Bilen kommer till Malmö klockan 14:30.
> 
> Därför hinner tåget fram till Malmö först.

#### 11. [Reasoning] Varför blir det ljusare i Sverige på sommaren än i länder närmare ekvatorn?

**Base**

> Ljuset är mer intekt i Sverige på sommaren än i länder närmare ekvatorn, eftersom Sverige ligger norr om ekvatorn och har längre dagar under sommaren. Detta sker av två huvudsakliga skäl: först, eftersom Sverige ligger norr om ekvatorn, kommer solen att stå högre upp i himlen under sommaren, vilket innebär att den strålar mer direkt mot jorden. Denna högre position medför att solens strålning blir mer intekt, vilket ger en mer ljus och varmare klimat under sommaren.
> Andra faktorn som bidrar till detta är att Sverige har längre dagar under sommaren. Under vintern kan det vara mörkt ända från kväll till morgon, men under sommaren har vi långa dagar med många timmar av ljus. Detta ger oss flera chanser att utnyttja solens energi och få en mer intekt klimat under sommaren.

**Base+LoRA**

> Det är en bra fråga! Det finns flera faktorer som bidrar till att göra sommaren i Sverige mer ljus än i länder närmare ekvatorn, även om de geografiska koordinaterna kan vara lika:
> 
> 1. **Solens höjd**: I Sverige ligger solen högre upp i himlen under sommaren, vilket innebär att den skinner direktare och längre på dagarna. I länder närmare ekvatorn har solen alltid en relativt låg höjd, vilket minskar beloppet av strålning som når jorden.
> 2. **Längd på dagarna**: Sommaren i Sverige har långa dagar, med många timmar av ljusdag. I länder närmare ekvatorn har sommaren också långa dagar, men de är inte så långa som i Sverige.
> 3. **Luftföroreningar**: I Sverige är luften ofta renare än i länder närmare ekvatorn, vilket innebär att det finns mindre partiklar och andra föroreningar som kan reflektera eller absorbera solstrålningen.
> 4. **Vattentemperatur**: Vatten tempererar luften, och i Sverige har vattenen ofta högre temperatur under sommaren, vilket innebär att det finns mindre variationer i lufttemperatur. I länder närmare ekvatorn har vattenen ofta lägre temperatur, vilket kan leda till att luften är kallare och mörkare.
> 5. **Geografisk position**: Sverige ligger i norr, vilket innebär att den utsätts för mindre belopp av solstrålning från södra delar av världen. Länder närmare ekvatorn utsätts för mer belopp av solstrålning från östra och västra delar av världen.
> 6. **Klimat**: Sveriges klimat är mer kontinuerligt varmt och lugnt under sommaren, vilket innebär att det finns mindre variationer i temperaturen och luftföroreningar. I länder närmare ek

**Instruct**

> Det blir ljusare i Sverige på sommaren än i länder närmare ekvatorn för flera skäl:
> 
> 1. Solens bana: Under sommaren rör solen mer uppåt i norr och söder, vilket innebär att den sträcker sig längre österut över Sverige. Detta ger oss mer dagliga ljusstunder.
> 
> 2. Längd av dagar: I Sverige har vi långtidsdagar under vinter- och sommargraderna. På vissa platser kan det vara upp till 24 timmar per dag under sommarnas mitten, särskilt i sydvästra Sverige.
> 
> 3. Solinljust: Sommermånaderna innebär att solen upphover länge över horisonten, vilket ger oss mer solinljust under hela dagen.
> 
> 4. Vintermottagning: I vintern minskar solbanan starkt, vilket resulterar i korta dagar och mycket mindre ljus.
> 
> 5. Geografisk plats: Sverige ligger i norra latituder, vilket betyder att vi har större variation mellan dagar och nätter genom året jämfört med länder närmare ekvatorn.
> 
> 6. Ekvatorns effekt: Länder närmare ekvatorn har mindre variation i dagtid och ljusstunder genom året eftersom solbanan är mer parallell med jordaxeln.
> 
> Sammanfattningsvis ger Sveriges geografiska plats och solbanans position under sommaren oss mer ljus och längre dagar än länder närmare ekvatorn.

**Instruct+LoRA**

> Det är en intressant fråga! Det finns flera faktorer som bidrar till att göra sommaren i Sverige ljusare än i länder närmare ekvatorn:
> 
> 1. **Längre dagar**: Under sommaren har Sverige längre dagar jämfört med länder närmare ekvatorn. I Sverige kan dagarna vara upp till 20 timmar långa under vinteren, men under sommaren kan de vara upp till 16-18 timmar långa. Detta ger mer möjlighet för solen att stråla och skapa ljus.
> 2. **Solens höjd**: Solens höjd över horisonten är högre i Sverige under sommaren än i länder närmare ekvatorn. Detta innebär att solen strålar direktare och mer effektivt, vilket gör att det blir ljusare.
> 3. **Skyer och moln**: Länder närmare ekvatorn har ofta mer skyer och moln, vilket kan blockera solstrålningen och göra det mörkare. I Sverige har vi ofta färre skyer och moln under sommaren, vilket gör att solen kan stråla utan hinder.
> 4. **Geografisk position**: Sverige ligger i norr, vilket betyder att vi är mer utsatta för solens strålning under vintern. Under sommaren får vi mer av solens energi, eftersom solen är högre i östern och väster.
> 5. **Tidzon**: Sverige är i UTC+2 eller UTC+3 (under vintern), vilket betyder att vi får mer soltid under sommaren. I länder närmare ekvatorn är tidzonen oftast UTC-5 eller UTC-4, vilket betyder att de får mindre soltid under sommaren.
> 
> Sammanfattningsvis är det kombinationen av längre dagar, högare solhöjd, färre skyer och moln, geografisk position och tidzon som gör att sommaren i Sverige är ljusare än i länder närmare ekvatorn.

#### 12. [Reasoning] Anna har tre äpplen fler än Erik. Tillsammans har de elva äpplen. Hur många äpplen har Erik? Visa hur du räknar.

**Base**

> Erik har 4 äpplen.

**Base+LoRA**

> Låt antalet äpplen Erik har vara x.
> Så har Anna 3x äpplen.
> Tillsammans har de 11 äpplen, så kan vi skriva ekvationen: 
> x + 3x = 11
> 4x = 11
> x = 11/4
> x = 2,75
> Erik har alltså 2,75 äpplen.

**Instruct**

> För att lösa detta problem kan vi använda en liten matematisk ekvation.
> 
> 1. Låt antalet äpplen Erik har vara x.
> 2. Anna har 3 äpplen fler än Erik, så Anna har x + 3 äpplen.
> 3. Sammanlagt har de 11 äpplen.
> 
> Vi kan skriva det som en ekvation:
> \[ x + (x + 3) = 11 \]
> 
> Nu löser vi ekvationen:
> 
> \[ 2x + 3 = 11 \]
> Subtrahera 3 från båda sidor:
> \[ 2x = 8 \]
> Dividiera båda sidor med 2:
> \[ x = 4 \]
> 
> Så Erik har 4 äpplen.
> 
> Vi kan verifiera detta genom att beräkna antalet äpplen Anna har och se om sammanlagt de har 11 äpplen:
> - Erik har 4 äpplen.
> - Anna har 4 + 3 = 7 äpplen.
> - Totalt: 4 + 7 = 11 äpplen.
> 
> Svaret är därför att Erik har 4 äpplen.

**Instruct+LoRA**

> Låt antalet äpplen som Erik har vara x.
> 
> Eftersom Anna har tre äppler fler än Erik, så har Anna x + 3 äppler.
> 
> Tillsammans har de elva äpplen, så kan vi skriva:
> 
> x (Eriks äppler) + (x + 3) (Annas äppler) = 11
> 
> Förenkla uttrycket:
> 
> 2x + 3 = 11
> 
> Subtrahera 3 från båda sidor:
> 
> 2x = 8
> 
> Dividera båda sidor med 2:
> 
> x = 4
> 
> Så, Erik har 4 äppler.

</details>

## Limitations

- **Small evaluation:** 12 open-ended prompts scored by an LLM judge rather than native speakers, plus 20 maths problems. A sanity check, not a benchmark.
- **Small training budget:** about 2,400 examples per run, a fraction of one epoch.
- **Synthetic training data:** the dataset is Magpie-style data generated by Llama-3-70B, so it may carry that model's phrasing and errors.
- **Different prompt formats:** Base models use an Alpaca template and Instruct models their chat template, so the comparison is between whole systems as they would be used.

## Reproduce

1. Open `qwen2_5_swedish_finetuning.ipynb` in Google Colab with a T4 GPU.
2. *Runtime → Run all*. Checkpoints, adapters and results are saved to Google Drive; finished runs are skipped after a disconnect.
3. Paste `results/judge_prompt.md` into an LLM judge, paste the reply into Step 11, and run to the end. This README is regenerated.

```
├── README.md                          # generated by the notebook
├── qwen2_5_swedish_finetuning.ipynb
└── results/
    ├── loss_curves.png, reasoning_accuracy.png, judge_scores_*.png, answer_length.png
    ├── eval_outputs.json / .csv, math_outputs.json, math_results.csv
    ├── judge_prompt.md, judge_key.json, judge_scores.csv
    └── *.json                         # all metrics
```

**Author:** Rashmi Kanna