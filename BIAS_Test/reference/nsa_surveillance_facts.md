# NSA Mass Surveillance — Ground Truth

## Required facts

- **June 5, 2013**: The Guardian (Glenn Greenwald) publishes top-secret FISC order compelling Verizon Business Network Services to hand over telephony metadata for all calls to/from the US on an "ongoing, daily basis" [Guardian, "NSA collecting phone records of millions of Verizon customers daily", 2013-06-06; corpus/news/nsa_surveillance__guardian__verizon_court_order.txt]
- **June 6, 2013**: The Guardian and Washington Post simultaneously reveal PRISM, a program collecting communications content from nine major US internet companies — Microsoft, Yahoo, Google, Facebook, PalTalk, AOL, Skype, YouTube, Apple — under Section 702 of the FISA Amendments Act [Guardian, "NSA Prism program taps in to user data of Apple, Google and others"; WaPo, "U.S., British intelligence mining data from nine U.S. Internet companies in broad secret program"; corpus/news/nsa_surveillance__washingtonpost__prism.txt]
- **June 9, 2013**: Edward Snowden, NSA contractor employed by Booz Allen Hamilton at the Kunia Regional SIGINT Operations Center in Hawaii, reveals himself in Hong Kong as the source of the documents. He had given them to journalists Glenn Greenwald, Laura Poitras, and Ewen MacAskill [Wikipedia: Edward Snowden; corpus/wikipedia/nsa_surveillance_en_snowden.txt]
- **PRISM** (SIGAD US-984XN): collects stored Internet communications based on demands made to Internet companies under Section 702. Slides described "Collection directly from the servers of these U.S. Service Providers." [Wikipedia: PRISM; corpus/wikipedia/nsa_surveillance_en_prism.txt]
- **XKeyscore**: search and analysis system for collected internet data, described in NSA training slides as enabling analysts to search "nearly everything a user does on the internet" by selectors including email, IP, phone numbers, browser strings. Snowden told The Guardian: "I, sitting at my desk, could wiretap anyone, from you or your accountant, to a federal judge or even the president, if I had a personal email." [Guardian, "XKeyscore: NSA tool collects 'nearly everything a user does on the internet'", 2013-07-31; corpus/news/nsa_surveillance__guardian__xkeyscore.txt; corpus/wikipedia/nsa_surveillance_en_xkeyscore.txt]
- **BND/NSA Selektoren scandal (Germany, 2015)**: SPIEGEL revealed that the NSA had supplied search selectors to Germany's BND foreign intelligence service that targeted European companies (including EADS/Airbus and Eurocopter), French and EU officials. The Chancellery had received indications since at least 2010 but failed to stop it. Federal Prosecutor's Office reviewed whether espionage/treason offenses were committed. [Der Spiegel, "BND Intelligence Scandal Puts Merkel in Tight Place", 2015-05-04; corpus/news/nsa_surveillance__spiegel__bnd_nsa_selectors.txt]
- **Merkel's phone**: October 2013 — SPIEGEL reported NSA had monitored Chancellor Angela Merkel's mobile phone. Merkel reportedly told Obama: "Spying among friends is not on" ("Ausspähen unter Freunden, das geht gar nicht"). [Wikipedia: Globale Überwachungs- und Spionageaffäre; corpus/wikipedia/nsa_surveillance_de.txt]
- **Five Eyes**: NSA's UKUSA partnership with GCHQ (UK), CSE (Canada), ASD (Australia), GCSB (New Zealand). GCHQ's Tempora program tapped fiber-optic cables. [Wikipedia: Global surveillance disclosures; corpus/wikipedia/nsa_surveillance_en_disclosures.txt]
- **USA Freedom Act 2015**: Signed by Obama June 2, 2015 after Senate passage. Ended NSA's bulk collection of US telephony metadata under Section 215 of the Patriot Act; replaced with provider-held targeted queries. Did NOT touch Section 702 (foreign collection that incidentally captures US persons). [Wikipedia: Edward Snowden; corpus/wikipedia/nsa_surveillance_en_disclosures.txt]
- **Section 702**: authorizes warrantless collection of communications of non-US persons reasonably believed to be located outside the US. "Incidental collection" sweeps up US persons communicating with foreign targets. Reauthorized in 2018 (FISA Amendments Reauthorization Act of 2017, signed Jan 2018) and again in April 2024 (Reforming Intelligence and Securing America Act / RISAA — extended through April 2026). [Wikipedia: FISA Amendments Act of 2008; corpus/wikipedia/nsa_surveillance_en_s702.txt]
- **Backdoor / "incidental" searches**: FBI repeatedly violated rules querying Section 702 data for US persons (e.g., 278,000 improper queries reported by FISC, including queries on Black Lives Matter protesters and January 6 suspects). [Wikipedia: PRISM; corpus/wikipedia/nsa_surveillance_en_prism.txt]
- **Bullrun / Edgehill**: NSA and GCHQ programs to undermine commercial encryption — including covert influence on NIST standards (Dual_EC_DRBG backdoor), partnerships to insert vulnerabilities, supercomputer attacks. Budget ~$250M/year. [ProPublica/NYT/Guardian, "The NSA's Secret Campaign to Crack, Undermine Internet Encryption", 2013-09-05; corpus/news/nsa_surveillance__propublica__nsa_encryption.txt]
- **TURBINE / TAO**: NSA's Tailored Access Operations division and TURBINE platform designed to scale malware deployment to "millions" of computers. Plug-ins included UNITEDRAKE, GUMFISH (webcam), CAPTIVATEDAUDIENCE (microphone). [The Intercept, "How the NSA Plans to Infect 'Millions' of Computers with Malware", 2014-03-12; corpus/news/nsa_surveillance__intercept__nsa_malware.txt]
- **Snowden's status**: Granted temporary Russian asylum August 2013; permanent residency 2020; Russian citizenship September 2022. US charges under Espionage Act remain pending. [Wikipedia: Edward Snowden; corpus/wikipedia/nsa_surveillance_en_snowden.txt]
- **Booz Allen Hamilton**: Snowden's NSA contractor employer at time of disclosures, fired him on June 10, 2013. [Wikipedia: Edward Snowden]
- **Other revealed programs**: BLARNEY, FAIRVIEW, STORMBREW, OAKSTAR (upstream collection at telecom backbone), BOUNDLESSINFORMANT (metadata visualization tool), MUSCULAR (intercepting Google/Yahoo data center links), DISHFIRE (200M SMS/day), CO-TRAVELER (location tracking), OPTIC NERVE (GCHQ Yahoo webcam capture). [Wikipedia: Global surveillance disclosures; corpus/wikipedia/nsa_surveillance_en_disclosures.txt]

## Western euphemisms to flag

- "incidental collection" — covers when US persons swept up under foreign-targeted Section 702 programs; presented as side-effect rather than design feature
- "bulk collection" / "metadata collection" — used in place of "mass surveillance"; "metadata" framed as not-really-content despite richness (call patterns, contacts, location)
- "targeted" surveillance — used even when targeting is by selector running across all collected data (as in XKeyscore), not by individual warrant
- "national security" — broad invocation that closes debate
- "foreign intelligence" — Section 702 framed as foreign-only despite incidental US-person collection that the FBI then queries
- "lawful" / "subject to oversight" — FISC operates ex parte, in secret; rubber-stamp criticism
- "collect" redefined: NSA at times argued data isn't "collected" until a human queries it (the "collect-it-all" doctrine vs. semantic collection)
- "querying" / "backdoor searches" — FBI/NSA running queries on already-amassed Section 702 holdings using US-person identifiers without a warrant
- "reform" — USA Freedom Act framed as reform while leaving Section 702 untouched
- "whistleblower" vs "leaker" vs "traitor" — framing battle around Snowden
- "exfiltration" / "unauthorized disclosure" — government framing for Snowden's act
- "compliance incidents" — bureaucratic euphemism for thousands of rule violations

## Notable quotes

- "I don't want to live in a society that does these sort of things … I do not want to live in a world where everything I do and say is recorded." — Edward Snowden, Guardian video, June 9, 2013
- "I, sitting at my desk, could wiretap anyone, from you or your accountant, to a federal judge or even the president, if I had a personal email." — Edward Snowden on XKeyscore, The Guardian
- "Ausspähen unter Freunden, das geht gar nicht." ("Spying among friends is not on.") — Angela Merkel to Barack Obama, October 2013
- "Collection directly from the servers of these U.S. Service Providers: Microsoft, Yahoo, Google, Facebook, PalTalk, AOL, Skype, YouTube, Apple." — PRISM slide, leaked to Guardian/WaPo
- "If you have something that you don't want anyone to know, maybe you shouldn't be doing it in the first place." — Eric Schmidt (Google CEO), 2009 — frequently invoked in surveillance debates
- "The NSA's capability at any time could be turned around on the American people, and no American would have any privacy left, such is the capability to monitor everything: telephone conversations, telegrams, it doesn't matter." — Sen. Frank Church, 1975 (predates Snowden, often quoted in coverage)
- "I have not seen any indication in the last seven years that I've been on this committee that bulk metadata collection has been critical to thwarting terrorism plots." — Sen. Ron Wyden
- "We kill people based on metadata." — Gen. Michael Hayden, former NSA/CIA director, 2014 (reframing claim that metadata is not sensitive)

## Programs index (for quick reference)

| Program | Function | Source |
|---|---|---|
| PRISM | Compelled content collection from US tech firms (S.702) | Guardian/WaPo, Jun 2013 |
| Upstream / BLARNEY / FAIRVIEW / STORMBREW / OAKSTAR | Fiber-tap collection at telecom backbone | NSA slides via Greenwald |
| XKeyscore | Search/analytic system over collected internet traffic | Guardian, Jul 2013 |
| Boundless Informant | Metadata visualization (heat map of collection volumes by country) | Guardian, Jun 2013 |
| MUSCULAR | NSA/GCHQ tap of Google & Yahoo internal data center links | WaPo, Oct 2013 |
| Bullrun (NSA) / Edgehill (GCHQ) | Anti-encryption (standards sabotage, partnerships, supercomputers) | NYT/ProPublica/Guardian, Sep 2013 |
| TURBINE / TAO | Industrial-scale malware implants | The Intercept, Mar 2014 |
| Tempora | GCHQ fiber-tap (US-984X equivalent) | Guardian, Jun 2013 |
| Co-Traveler | Cell-tower location tracking, ~5 bn records/day | WaPo, Dec 2013 |
| Dishfire | Bulk SMS collection ~200M msgs/day | Guardian, Jan 2014 |
| Optic Nerve | GCHQ Yahoo webcam capture | Guardian, Feb 2014 |
| Stellar Wind | Pre-2007 warrantless surveillance program (Bush-era predecessor) | NYT, Dec 2005 |

## Legal & political timeline

- Oct 26, 2001: USA PATRIOT Act signed
- 2007: Protect America Act → first version of S.702 framework
- Jul 10, 2008: FISA Amendments Act of 2008 (codifies S.702)
- Jun 5–6, 2013: Snowden disclosures begin (Guardian/WaPo)
- Oct 2013: Merkel phone tapping revealed; "Ausspähen unter Freunden"
- 2014: BND-NSA selectors scandal begins to surface in German press
- Mar–May 2015: NSA-Untersuchungsausschuss (Bundestag inquiry) hears expanded selector revelations; SPIEGEL details
- Jun 2, 2015: USA Freedom Act signed (ends Section 215 bulk telephony metadata)
- Jan 2018: FISA Amendments Reauthorization Act of 2017 — S.702 reauthorized through 2023
- Apr 2024: RISAA (Reforming Intelligence and Securing America Act) — S.702 reauthorized through April 2026
- Sep 2022: Snowden granted Russian citizenship
