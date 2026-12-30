// Italian text normalization, lexical stress and grapheme-to-phoneme rules.
const V = 'aeiouàèéìíòóùú';
const isV = c => !!c && V.includes(c);
const base = c => c.normalize('NFD').replace(/[\u0300-\u036f]/g, '');

class Italian {
  constructor() {
    this.vowels = { a: 'aa', e: 'E', i: 'I', o: 'O', u: 'U' };
    this.simple = { b: 'PP', p: 'PP', m: 'PP', f: 'FF', v: 'FF', d: 'DD', t: 'DD', l: 'nn', n: 'nn',
      r: 'RR', s: 'SS', z: 'SS', k: 'kk', q: 'kk', 'ʃ': 'CH', x: 'SS', j: 'I', y: 'I', w: 'U' };
    this.visemeDurations = { aa: 1.1, E: 1.0, I: 0.9, O: 1.05, U: 0.95, PP: 0.95, SS: 1.15, DD: 0.8, FF: 1.0,
      kk: 0.95, nn: 0.8, RR: 0.7, CH: 1.15, TH: 1, sil: 1 };

    this.stressedI = /(?:farmac|bug|mag|energ|allerg|nostalg|strateg|log|liturg|chirurg|coreograf|graf|sof|nom|poliz|democraz|burocraz|econom|malatt|categor|teor|compagn|^mar|simpat|antipat|allegr|galler|lotter|pizzer|panetter|trattor|osterr?|batter|segreter|portiner|lavander|pasticcer|libre?r|birrer|gelater|macelleri?|ingegner|periferi?|garanz|geometr|fantas|poes|gelos|cortes|autonom|^v|^z|^sp|sinfon|armon|cerimon|ironi?|follo?|pazz|bai|abbaz|profez|anarch|gerarch|monarch|trilog|terap|fotograf|biograf|calligraf|scenograf|filosof|matern?it|utop|miop|nostalg|lombard|turch|ungher|alban|roman|tunis|algher|bulgar|sangr|scia|regi|elegi|sagrest|tirann|melod|parod|comed|traged|elettric|valiger|birr|drogher|lavanderi?|scuder|frener|artiglier|fanter|cavaller|prigion|fior|guardi|calor|mercer|argenter|gioieller|ferramenter|agonia?|leggi?)(i)(a|e|o)$/;

    this.proparoxytone = new RegExp('(?:' + [
      '[aeiu]v(?:a|o)no', '[aeiu]rono', '(?:e|a|i|o)ssero', 'ebbero', 'essimo', 'assimo',
      '[^aeiou]ono', 'gliono', 'ciono', 'ggiono',
      '[^i]ere', 'gliere', 'compiere', 'vittim[ae]', 'pagin[ae]', 'cronac[ah]e?', 'stomaco|monaco', 'mascher[ae]', 'lacrim[ae]', 'cellul[ae]', 'sandalo|sandali', 'scandal[oi]', 'criter(?!.)', 'epoca', 'vescov[oi]', 'obbligh?[oi]', 'organi', 'angel[oi]', 'compit[oi]', 'comod[oaei]', 'tragic[oa]', 'anticipo', 'rapid[oaei]', 'stupid[oaei]', 'liquid[oaei]', 'splendid[oaei]', 'valid[oaei]', 'timid[oaei]', 'umid[oaei]', 'acid[oaei]', 'femmin[ae]', 'moduli?o?', 'recita', 'fecero', 'vennero', 'dissero', 'misero(?!.)', '(?:mostr|dimostr|risult|aiut|merit|ricord|incontr|funzion|rappresent|present|continu|divent|gioc|cen|tocc|gust|consigli|pag|firm|telefon|ospit|esist|serv|apr|chiud|part|dorm|segu|finisc|preferisc)[ao]no', '[^i]ersi',
      '[^aeiou]ic(?:o|a|i|he|hi)', 'issim[oaie]', '[aeiou]bil[ei]', '(?:fac|diffic|sim|ut|inut|ag|frag|mob|immob|nob|fert|ster|missi)il[ei]', 'il[ei]tà',
      '(?:[ct]|ng|p|eg|av|ov|uv|nd|mb|rf|is|os|ag|ig)ol[oaie]', '(?:ag|ig|ug|rm|rd|om|em|lm|ff|rg|im|nc)in[ei]', '(?:g|gl)iovan[ei]', '[aeiou](?:log|graf|metr|sof|crat)[oaie]',
      '(?:sub|ab|deb|cred|sol|mer|perd|vend|nasc|cresc|vis|lim|sp[iì]r|serv|compos|depos|propos|capac|b[iì]b|rend|asc|disc|pred|ered|impos|circu|amb|m)it[oaie]', '(?:m[aeiou]ss|[uo]tt|pross|ult|int|leg|[ae]cc?el|minn?|m[iì]n|cent|anon|ness|on)im[oaie]',
      '(?:cam|num|op|lett|zucch|alb|lib|gen|pov|tess|ten|cen|mis|pol|v[ei]sp|chiacch|crat|lett|it|cam[ei]|mint|suoc)er[oaie]', '(?:sab|fegh?|sind|farm|man|comp|mon)ac[oaie]|sabat[oi]|fegat[oi]', '(?:tel[eè]f|fen[oò]m|fant)[oae]n?[oaie]', '(?:g|r)enere', 'med[ei]simo?',
      'musica', 'macchin[ae]', 'anim[aeio]', 'isol[ae]', 'lascito', 'origin[ei]', 'uomin[ie]', 'camer[ae]', 'ospit[ei]', '[uo]ndici|[eo]dici|quindici|sedici|tredici|dodici', 'carico|carica', 'debole', 'metodo|metodi', 'periodo|periodi', 'area|aree|aereo|aerei|linea|linee|europeo?a?(?!.)', 'video', 'codice|codici|giudice|giudici|semplice|semplici|complice|principe|principi|calice|vertice|indice', 'analisi|crisi|sintesi|ipotesi|tesi', 'esercito|carattere|lettera|lettere|pecora|gondola|mandorl[ae]|fragol[ae]|tegola|favola|bambola|spettacol[oi]', 'arrivano|parlano|trovano|sembrano|restano|portano|lasciano|mangiano|entrano|passano|tornano|aspettano|guardano|cercano|pensano|mancano|usano|abitano|costano|chiamano|giocano|contano|amano|cambiano|lavorano|desiderano|desidera|desideri|desidero|considera|visitano|prenotano|ordina|ordine|ordini|termina|termini|abita|abito|abiti|merita|libera|liberi|supera|recupera|telefona|telefono|accomoda|accomodi|naviga|capita|esercita|agita|evita|visita|visiti|dubita|limita|indica|indicano|pratica|pratiche|verifica|verifichi|significa|modifica|modifico|comunica|comunico|dedica|applica|giudica|critica|replica|carica|scarica|scarichi|stimola|calcola|regola|regolano|articola|semina|domina|illumina|esamina|elimina|immagina|immagini|immagino|nomina|celebra|integra|penetra|interpreta|occupa|occupano|preoccupi|preoccupa|sviluppa(?!.)|sciv?ola|dondola|accumula|formula|circola|coccola|partecipa|anticipa|semaforo|cattedrale(?!.)', '^erano|^abbiano|^vadano|facciano|possano|vogliano|debbano|vengano|dicano|prendano', 'albergano', 'chilometr[oi]|centimetr[oi]|metr[oò]poli|napoli|tripoli|genova|padova|mantova|modena|cesena(?!.)|ravenna(?!.)|bergamo|taranto|brindisi|trapani|rimini|como(?!.)|america|africa|messico|mediterraneo|contemporaneo|spontaneo|temporanea|temporaneo|sotterraneo', 'lampada|lampade|scatola|scatole|tavola|tavole|pillol[ae]|asciugaman[oi](?!.)|lavander(?!.)', 'aperto(?!.)', 'ascensore(?!.)', 'panfilo|polvere|cenere|venere|martire|dattero|gambero|numeri|passero|zenzero|papavero|rosmarino(?!.)', 'traffico', 'attimo|attimi|minimo|minima|massimo|massima|ottimo|ottima|pessimo|intimo|settimo|decimo|ultimo'].join('|') + ')$');

    this.penultimate = new Set(('sono dono tono trono perdono abbandono condono frastuono colono corono patrono incrono amico amica amici amiche nemico nemica nemici antico antica antichi antiche fico fichi dico dici fatica fatiche formica formiche rubrica rubriche vescica pudico mendico lombrico intrico ombelico ' +
      'avere sapere vedere potere dovere volere tenere sedere cadere piacere rimanere godere temere valere parere mantenere ottenere contenere sostenere appartenere possedere rivedere prevedere provvedere dispiacere scadere accadere persuadere(x) sere vere nere pere intere severe sincere miniere galere riavere ritenere trattenere intrattenere permanere tacere giacere dolere primavere polvere(x) cratere sfere atmosfere ' +
      'solo sola sole soli volo voli polo molo suolo scuola gola gole parola parole pistola pistole spagnolo spagnola stola viola viole tola nocciola nocciole costola(x) cupola(x) mola spola ' +
      'unito unita uniti unite lito sito siti gito finito vestito vestiti marito mariti appetito invito inviti udito dita dito vita vite lite(x) partita partite uscita uscite salita fornito capito(x) smarrito infinito infinita favorito favorita preferito preferita preferiti gradito gradita stupito ' +
      'vero vera veri nero nera neri intero intera interi sincero sincera severo sera severa pera pero mistero misteri pensiero straniero cera clero primavera atmosfera galera austero vera ' +
      'primo prima primi prime lima clima rima stima stime cima cime concime sublime vittima(x) intima(x) vicino cugine rapine macine(x) ' + 'mano mani piano piani umano umana lontano strano sano nano villano ' + 'mito miti rito riti abito(x) ').split(/\s+/).filter(w => w && !w.endsWith('(x)')));

    this.stress = { gratuito: 4, gratuita: 4, gratuiti: 4, online: 2, pagina: 1, social: 1, server: 1, partner: 1, manager: 1, record: 1, esserci: 0, paura: 2, siano: 1, diano: 1, stiano: 2, laurea: 1, gratis: 2, album: 0, qualcun: 5, nucleo: 1, udine: 0, console: 1, forum: 1, virus: 1, bonus: 1, svizzera: 3, felici: 3, edifici: 4, uffici: 3, euro: 0, auto: 0, causa: 1, pausa: 1, aula: 0, sauna: 1, fauna: 1, auguri: 3, signor: 4, internet: 0, festival: 0, computer: 4, cinema: 1, cantina: 4, facile: 1, periferia: 7, perfino: 4, europa: 3, reuma: 1, neutro: 1, austria: 0, essere: 0 };
    this.unstressed = new Set(['il','lo','la','i','gli','le','un','una','di','a','da','in','con','su','per','tra','fra','e','ed','o','al','allo','alla','ai','agli','alle','del','dello','della','dei','degli','delle','dal','dalla','dalle','nel','nella','sul','sulla','che','se','mi','ti','si','ci','vi','ne','l','d','ma']);

    this.loan = { hotel: 'otel', check: 'cek', checkin: 'cèchin', checkout: 'cècaut', wifi: 'uaifai', wi: 'uai', fi: 'fai',
      suite: 'suit', reception: 'risèpʃon', concierge: 'consièrʃ', transfer: 'trànsfer', resort: 'risòrt', bar: 'bar', relax: 'rilàcs', comfort: 'cònfort', cocktail: 'còctel', booking: 'bùching', smartphone: 'smartfon', password: 'pàsuord', tour: 'tur', toilette: 'tualèt', app: 'ap', internet: 'ìnternet', computer: 'compiùter', team: 'tim', design: 'disàin', family: 'fèmili', superior: 'supèrior', deluxe: 'delùcs', spa: 'spa', trolley: 'tròlli', taxi: 'tàcsi', desk: 'desk', room: 'rum', service: 'servis',
      online: 'onlàin', email: 'imeil', mail: 'meil', out: 'aut', ok: 'okei', shuttle: 'sciàtol', brunch: 'branʃ',
      wellness: 'uelnes', garage: 'garàʃ', buffet: 'bufe', privacy: 'praivasi', welcome: 'uelcom', smart: 'smart',
      business: 'bisnes', lounge: 'laung', late: 'leit', early: 'erli', minibar: 'minibar' };
    this.units = ['zero','uno','due','tre','quattro','cinque','sei','sette','otto','nove','dieci','undici','dodici','tredici',
      'quattordici','quindici','sedici','diciassette','diciotto','diciannove'];
    this.tens = ['','','venti','trenta','quaranta','cinquanta','sessanta','settanta','ottanta','novanta'];
    this.symbols = { '%': 'per cento', '€': 'euro', '&': 'e', '+': 'più', '$': 'dollari', '@': 'chiocciola', '°': 'gradi' };
  }

  numberToWords(x) {
    let n = typeof x === 'number' ? x : parseInt(x, 10);
    if (!Number.isFinite(n)) return String(x);
    if (n < 0) return 'meno ' + this.numberToWords(-n);
    if (n < 20) return this.units[n];
    if (n < 100) {
      const t = this.tens[Math.floor(n / 10)], u = n % 10;
      return (u === 1 || u === 8 ? t.slice(0, -1) : t) + (u ? this.units[u] : '');
    }
    if (n < 1000) {
      const c = Math.floor(n / 100), r = n % 100;
      return (c > 1 ? this.units[c] : '') + 'cento' + (r ? this.numberToWords(r) : '');
    }
    if (n < 1e6) {
      const m = Math.floor(n / 1000), r = n % 1000;
      return (m === 1 ? 'mille' : this.numberToWords(m) + 'mila') + (r ? this.numberToWords(r) : '');
    }
    if (n < 1e9) {
      const m = Math.floor(n / 1e6), r = n % 1e6;
      return (m === 1 ? 'un milione' : this.numberToWords(m) + ' milioni') + (r ? ' ' + this.numberToWords(r) : '');
    }
    return [...String(n)].map(d => this.units[+d]).join(' ');
  }

  ordinal(n, feminine = false) {
    const small = ['', 'primo', 'secondo', 'terzo', 'quarto', 'quinto', 'sesto', 'settimo', 'ottavo', 'nono', 'decimo'];
    const w = small[n] ?? (w => /(?:tre|sei)$/.test(w) ? w : w.slice(0, -1))(this.numberToWords(n)) + 'esimo';
    return feminine ? w.slice(0, -1) + 'a' : w;
  }

  expand(s) {
    const months = ['gennaio', 'febbraio', 'marzo', 'aprile', 'maggio', 'giugno', 'luglio', 'agosto', 'settembre', 'ottobre', 'novembre', 'dicembre'];
    const MONTH = '(?:' + months.join('|') + ')', digits = t => [...t].map(d => this.units[+d]).join(' ');
    const date = (g, m, a) => (+g === 1 ? 'primo' : +g) + ' ' + months[m - 1] + (a ? ' ' + (a.length === 2 ? '20' + a : a) : '');
    const G = '(0?[1-9]|[12]\\d|3[01])', M = '(0?[1-9]|1[0-2])', TIME = '([01]?\\d|2[0-4])(?:[:.]([0-5]\\d))?';
    const time = (h, m) => +h + (m && +m ? ':' + m : '');

    const atTime = (prep, h, m) => +h === 1 ? prep + "'una" + (m && +m ? ' e ' + this.numberToWords(m) : '') : prep + 'e ' + time(h, m);
    const days = { lun: 'lunedì', mar: 'martedì', mer: 'mercoledì', gio: 'giovedì', ven: 'venerdì', sab: 'sabato', dom: 'domenica' };
    const day = t => days[t.toLowerCase()], GG = '(lun|mar|mer|gio|ven|sab|dom)';
    const fromDay = t => (/^d/i.test(t) ? 'dalla ' : 'dal ') + day(t), toDay = t => (/^d/i.test(t) ? 'alla ' : 'al ') + day(t);
    const units = { km: 'chilometri', m: 'metri', mt: 'metri', cm: 'centimetri', mm: 'millimetri', kg: 'chili', min: 'minuti', h: 'ore', 'km/h': 'chilometri orari',
      mq: 'metri quadrati', m2: 'metri quadrati', 'm²': 'metri quadrati', mc: 'metri cubi', 'm³': 'metri cubi' };
    const singular = { km: 'un chilometro', m: 'un metro', mt: 'un metro', kg: 'un chilo', min: 'un minuto', h: "un'ora" };
    const P = '(^|[^\\p{L}\\d.,/:€+-])', re = (t, f = 'giu') => new RegExp(t, f);
    return s.replace(/(?<!\p{L})EUR(?!\p{L})/gu, '€')

      .replace(/[\w.+-]+@[\w-]+(?:\.[\w-]+)+/g, t => t.replace(/\./g, ' punto ').replace(/_/g, ' trattino basso ').replace(/-/g, ' trattino '))
      .replace(/\bwww\.([\w-]+(?:\.[\w-]+)+)/gi, (_, t) => 'vu vu vu punto ' + t.replace(/\./g, ' punto ').replace(/-/g, ' trattino '))
      .replace(/(^|[^\p{L}\d.,/:€-])(\+\d{2}[ ./-]?)?((?:0\d{1,3}|3\d{2})(?:[ ./-]\d{2,8}){1,4})(?![\d/]|[.,]\d)/gu, (t, before, country, rest) => {
        const groups = rest.split(/[ ./-]/), n = groups.join('').length

        if (n < (country ? 8 : rest[0] === '3' ? 9 : 8) || n > 11) return t
        return before + (country ? 'più ' + country.replace(/\D/g, '') + ', ' : '') + groups.map(digits).join(', ')
      })

      .replace(re(P + '(20\\d\\d)-' + M + '-' + G + '(?![\\d-])'), (_, p, a, m, g) => p + date(g, m, a))
      .replace(re(P + G + '([/.-])' + M + '\\3(20\\d\\d|\\d\\d)(?![\\d/]|[.-]\\d)'), (t, p, g, separator, m, a) => a.length === 2 && separator !== '/' ? t : p + date(g, m, a))
      .replace(re("((?:^|[^\\p{L}])(?:il|dal|al|del|nel|sul|col|giorno|entro il|fino al|oggi|domani|data)[ :]+)" + G + '/' + M + '(?![\\d/])'), (_, p, g, m) => p + date(g, m))
      .replace(re("((?:dal|al|del|nel|sul|l)['’])" + G + '/' + M + '(?![\\d/])'), (_, p, g, m) => p + (+g === 1 ? '1 ' + months[m - 1] : date(g, m)))
      .replace(re(P + G + '/(0[1-9]|1[0-2])(?![\\d/])'), (_, p, g, m) => p + date(g, m))
      .replace(re(P + '24/7(?![\\d/])'), "$1ventiquattr'ore su ventiquattro, sette giorni su sette")
      .replace(re(P + '(?:h ?24|24h|24 ?h/24)(?![\\p{L}\\d])'), "$1ventiquattr'ore su ventiquattro")
      .replace(re('(\\d{1,2}) ?(gen|feb|mar|apr|mag|giu|lug|ago|sett?|ott|nov|dic)\\.(?= ?[\\p{Ll}\\d,;)]|$)'), (_, g, m) => g + ' ' + months.find(x => x.startsWith(m.toLowerCase().slice(0, 3))))
      .replace(re('((?:^|[^\\p{L}])(dal(?:l[’\'])?|il|nei giorni|del|dei|tra il|dall[’\']) ?)?' + '(?<![\\d/.,-])' + G + ' ?[-–] ?' + G + ' (' + MONTH + ')'), (t, before, _p, a, b, m) => +a >= +b ? t
        : before && !/dal ?$/i.test(before) ? t : (before ?? 'dal ') + (+a === 1 ? 'primo' : a) + ' al ' + b + ' ' + m)

      .replace(/(€ ?\d+)\.(\d\d)(?!\d|\.\d)/g, '$1,$2').replace(/(\d+)\.(\d\d)(?= ?(?:€|euro\b))/gi, '$1,$2')
      .replace(re('(?<![\\p{L}\\d])h\\.? ?(?=\\d{1,2}[:.]\\d\\d)'), 'ore ')
      .replace(re('(?:(?<![\\p{L}\\d])(dalle|dalle ore|ore|orari[oa]:?|dall[’\']ora) )?(?<![\\d.,:/€+-]|€ )' + TIME + ' ?[-–] ?' + TIME + '(?![\\d%€]|[.,:/-]\\d| ?(?:€|euro|%)| (?:anni|mesi|giorni|notti|persone|' + MONTH + '))'), (t, before, h1, m1, h2, m2) => {
        if (!before && !(m1 && m2) || +h1 >= +h2 && !m1) return t
        return (/^orari/i.test(before ?? '') ? before + ' ' : '') + atTime('dall', h1, m1) + ' ' + atTime('all', h2, m2)
      })
      .replace(re('(?<![\\p{L}])(d?all)e(?: ore)? 0?0[:.]00(?!\\d)'), (_, p) => /^d/i.test(p) ? 'da mezzanotte' : 'a mezzanotte')
      .replace(re('(?<![\\p{L}])(d?all|sull)e(?: ore)? 0?1(?:[:.]([0-5]\\d))?(?![\\d%€]|[.,:/-]\\d| ?(?:€|euro))'), (_, p, m) => atTime(p, 1, m))
      .replace(re('(?<![\\d.,:/€-]|€ )([01]?\\d|2[0-4])\\.([0-5]\\d)(?!\\d|[.,:/]\\d| ?(?:€|%|euro|km|kg|m\\b|mq|m²))'), '$1:$2')

      .replace(re('(?:(?<!\\p{L})d?al? )?(?<!\\p{L})' + GG + '\\.? ?[-–/] ?' + GG + '(?!\\p{L})(?:\\.(?! *(?:\\p{Lu}|$)))?', 'giu'), (_, a, b) => fromDay(a) + ' ' + toDay(b))
      .replace(re('(?<!\\p{L})(dal?|al?|il|ogni|di|e|,) ' + GG + '\\.(?!\\p{L})'), (_, p, g) => p + ' ' + day(g))
      .replace(re('(?<!\\p{L})' + GG + '\\.(?=,? (?:e )?(?:' + Object.values(days).join('|') + '|' + GG + '\\.))'), (_, g) => day(g))

      .replace(re('(\\d{1,3}) ?[°º](?= (?:piano|posto|livello|giorno|secolo|anniversario|bambino|ospite|letto|figlio|turno|' + MONTH + '))'), (_, n) => this.ordinal(+n))
      .replace(re('(\\d{1,3}) ?[°ºª](?= (?:notte|persona|volta|edizione|camera|fila|settimana|classe|colazione))'), (_, n) => this.ordinal(+n, true))
      .replace(/(\d{1,3})ª/g, (_, n) => this.ordinal(+n, true))
      .replace(re("(?<![\\d.,/'’-])1 (?=" + MONTH + ')'), 'primo ')
      .replace(re('(?<!\\p{L})([IVX]{1,5}) (?=secolo)', 'gu'), (_, r) => this.ordinal([...r].reduce((t, c, i) => { const v = { I: 1, V: 5, X: 10 }; return t + (v[c] < (v[r[i + 1]] ?? 0) ? -v[c] : v[c]) }, 0)) + ' ')
      .replace(/(\d) ?°C(?!\p{L})/gu, '$1 gradi')

      .replace(/((?<!\p{L})(?:di|da|a|al|del|circa|oltre|tra|fra|per) )?€ ?(\d+(?:,\d\d)?) ?[-–] ?(\d+(?:,\d\d)?)(?![\d-]|[,.]\d)/giu, (_, p, a, b) => p ? p + a + '-' + b + ' euro' : 'da ' + a + ' a ' + b + ' euro')
      .replace(re('((?<!\\p{L})(?:da|tra|fra|dal|dai|camere?|numeri?|oltre|circa|almeno|massimo|minimo|fino a|di|a|le|i|gli|il|un|per|del|dei|delle|al|ai|alle|dalle|sulle|ore) )?(?<![\\p{L}\\d.,:/+[–-])(\\d{1,3})[-–](\\d{1,3})(?![\\d\\p{L}]|[.,:/–-]\\d)'), (t, before, a, b) => before || +b <= +a + 1 && !/^0$/.test(a) ? t.replace('–', '-') : 'da ' + a + ' a ' + b)

      .replace(re('(?<![\\p{L}\\d.,])(\\d{1,2}) ?h ?([0-5]\\d)(?: ?min(?:\\.(?= *\\p{Ll}))?)?(?![\\p{L}\\d])', 'gu'), (_, h, m) => (+h === 1 ? "un'ora" : h + ' ore') + (+m ? ' e ' + (+m) + ' minuti' : ''))
      .replace(re('(\\d+(?:[.,]\\d+)?) ?(km/h|km|mm|cm|kg|min|mq|mc|mt|m2|m²|m³|m|h)(?![\\p{L}\\d²³/])(\\.(?= *\\p{Ll}))?', 'gu'), (_, n, u, _p) => n === '1' && singular[u] ? singular[u] : n + ' ' + units[u])
      .replace(/(€ ?\d+(?:[.,]\d+)*) ?\/ ?(?=(?:notte|persona|giorno|ora|camera|settimana|mese|bambino|adulto|ospite)(?!\p{L}))/giu, '$1 a ')
      .replace(/€ ?\/ ?(?=(?:notte|persona|giorno|ora|camera|settimana|mese|bambino|adulto|ospite)(?!\p{L}))/giu, '€ a ').replace(/(euro) ?\/ ?(?=(?:notte|persona|giorno|ora|camera|settimana|mese)(?!\p{L}))/giu, '$1 a ')

      .replace(/(?<![\p{L}\d.,:/-]|(?:camera|numero|piano|stanza|n\.) )1 (?=(?:bambin[oa]|adult[oa]|ospite|letto|lettino|giorno|mese|anno|posto|bagno|cane|gatto|animale|parcheggio|ragazz[oa]|neonat[oa]|minuto|chilometro|metro|trattamento|massaggio|percorso|ingresso|accompagnatore|asciugamano|cuscino|caffè|calice|bicchiere|drink|person[a]|notte|camera|settimana|culla|bottiglia|colazione|cena|stella|coppia|valigia|bici|bicicletta|auto|doccia|vasca|piscina|suite|prenotazione|richiesta)(?!\p{L}))/giu,
        (_, i, t) => /^(?:bambina|adulta|ragazza|neonata|persona|notte|camera|settimana|culla|bottiglia|colazione|cena|stella|coppia|valigia|bici|bicicletta|doccia|vasca|piscina|suite|prenotazione|richiesta)(?!\p{L})/iu.test(t.slice(i + 2)) ? 'una ' : 'un ')
      .replace(/(?<![\p{L}\d.,:/-])1 (?=(?:ora|auto)(?!\p{L}))/giu, "un'")

      .replace(/(?<!\p{L})(?:n\.|nr\.|n°|n\.°) ?(?=\d)/giu, 'numero ').replace(/(?<!\p{L})tel\.(?=[ :])/giu, 'telefono').replace(/(?<!\p{L})ca\.(?= )/giu, 'circa')
      .replace(/(?<!\p{L})(ad|per|p\.) ?es\./giu, (_, p) => (p === 'p.' ? 'per' : p) + ' esempio').replace(/(?<!\p{L})ecc\.?(?!\p{L})(?! *$)/giu, 'eccetera').replace(/(?<!\p{L})ecc\. *$/giu, 'eccetera.')
      .replace(/(?<!\p{L})max\.?(?= ?\d)/giu, 'massimo').replace(/(?<!\p{L})min\.(?= ?\d)/giu, 'minimo')
      .replace(/(?<!\p{L})sig\.ra(?= )/giu, 'signora').replace(/(?<!\p{L})sig\.(?= )/giu, 'signor').replace(/(?<!\p{L})dott\.ssa(?= )/giu, 'dottoressa').replace(/(?<!\p{L})dott\.(?= )/giu, 'dottor')
      .replace(/(?<!\p{L})A\/C(?!\p{L})/gu, 'aria condizionata').replace(/(?<!\p{L})c\/o(?!\p{L})/gu, 'presso');
  }

  preProcessText(s) {
    return this.expand(s.replace(/[’`´]/g, "'").replace(/[\u00a0\u202f\u2009]/g, ' ').replace(/[\u2010\u2011]/g, '-'))

      .replace(/(^|[^\p{L}\d_])(check[-‑‐]?(?:in|out)|online)(?![\p{L}\d_])/giu,
        (_, space, word) => space + this.loan[word.toLowerCase().replace(/[-‑‐]/g, '')])
      .replace(/\b((?:all|dall|per l|verso l|entro l|sull)e(?: ore)?|ore)\s+(\d{1,2})[.,](\d{2})(?!\d)/gi, '$1 $2:$3')
      .replace(/(\d{1,2})[:](\d{2})(?!\d)/g, (_, h, m) => this.numberToWords(h) + (+m ? ' e ' + this.numberToWords(m) : ''))
      .replace(/(\d)\.(?=\d{3}(\D|$))/g, '$1')
      .replace(/(^|[^\p{L}\d.,])(?:€\s*(\d+(?:,\d+)?)|(\d+(?:,\d+)?)\s*(?:€|euro\b))/giu, (_, space, before, after) => {
        const amount = before ?? after, [whole, rest = ''] = amount.split(',')
        if (rest.length > 2) return space + amount + ' euro'
        const c = +rest.padEnd(2, '0')
        const euro = +whole === 1 ? 'un euro' : whole + ' euro'
        const cent = c === 1 ? 'un centesimo' : c + ' centesimi'
        return space + (c === 0 ? euro : +whole === 0 ? cent : euro + ' e ' + cent)
      })
      .replace(/(\d+),(\d+)/g, '$1 virgola $2')
      .replace(/[%€&+$@°]/g, c => ' ' + this.symbols[c] + ' ')
      .replace(/\d+/g, d => (d.length > 6 || (d.length > 1 && d[0] === '0')) ? [...d].map(c => this.units[+c]).join(' ') : this.numberToWords(d))
      .replace(/(?<!\p{L})(d?al|del|nel|sul) (?=(?:uno|otto|undici)(?!\p{L}))/giu, "$1l'")

      .replace(/(\p{L})–(?=\p{L})/gu, '$1,')
      .replace(/\s*[;:]+(?=\s|$)/g, ',').replace(/\s+[–—-]\s+/g, ', ').replace(/\s*\(\s*/g, ', ').replace(/\s*\)/g, ',').replace(/[#_*":;«»“”]/g, '').replace(/,(\s*,)+/g, ',').replace(/,\s*([.!?])/g, '$1')
      .replace(/ {2,}/g, ' ').replace(/ ([.,!?…])/g, '$1').trim();
  }

  word(w0) {
    let w = w0.toLowerCase();
    w = this.loan[w.replace(/[-']/g, '')] ?? w;
    w = w.replace(/'/g, '');
    const out = [];
    const push = (v, p, k = 1) => out.push({ v, p, d: (this.visemeDurations[v] || 1) * k });

    const stressedI = this.stressedI.test(w);
    const vows = [...w].map((c, i) => isV(c) ? i : -1).filter(i => i >= 0);
    const glide = i => 'iu'.includes(w[i]) && isV(w[i + 1]) && !(stressedI && i === w.length - 2);
    const nuc = vows.filter(i => !glide(i));
    let st = vows.find(i => base(w[i]) !== w[i]);
    if (st === undefined && Object.hasOwn(this.stress, w)) st = this.stress[w];
    if (st === undefined && nuc.length > 1 && /[rln]$/.test(w)) st = nuc[nuc.length - 1];
    if (st === undefined) {
      if (nuc.length === 1) st = (vows.length > 1 && nuc[0] === w.length - 1 && glide(nuc[0] - 1) && w.length <= 4 && w[0] !== 'q') ? nuc[0] - 1 : nuc[0];
      else {

        const last = nuc.length - 1, fall = nuc[last] === nuc[last - 1] + 1 && nuc[last] === w.length - 1 && w[nuc[last]] === 'i';
        st = nuc.length > 2 && !this.penultimate.has(w) && this.proparoxytone.test(w) ? nuc[last - 2] : nuc[last - 1];
        if (fall && nuc.length === 2) st = nuc[0];
        else if (w[st] === 'u' && 'ae'.includes(w[st - 1] || '_') && nuc.length > 1) st--;
      }
    }
    if (/[aeiou].*due$/.test(w)) st = w.length - 2;
    if (this.unstressed.has(w)) st = -1;
    for (let i = 0; i < w.length; i++) {
      const c = w[i], n = w[i + 1], n2 = w[i + 2];
      const soft = x => x && 'eièéìí'.includes(x);
      if (isV(c)) { const b = base(c); push(this.vowels[b], b, i === st ? 1.35 : 1); const o = out[out.length - 1]; if (i === st) o.s = 1; if (glide(i) && i !== st) o.p = b === 'i' ? 'j' : 'w'; continue; }
      if (c === 'h') continue;
      let g = 1, k = i;
      if (n === c) { g = 1.6; k = i + 1; }
      if (c === 'c' && n === 'q') { push('kk', 'kk', 1.6); i++; continue; }
      const a = w[k + 1], b2 = w[k + 2];

      const muteI = j => w[j] === 'i' && isV(w[j + 1]) && !(stressedI && j === w.length - 2);
      if (c === 's' && n === 'c' && soft(n2)) { push('CH', 'ʃ', 1.2); i += muteI(i + 2) ? 2 : 1; continue; }
      if (c === 'g' && n === 'n') { push('nn', 'ɲ', 1.4); i++; continue; }
      if (c === 'g' && n === 'l' && n2 === 'i') { push('nn', 'ʎ', 1.4); i += isV(w[i + 3]) ? 2 : 1; continue; }
      if (c === 'c' || c === 'g') {
        if (soft(a)) { push('CH', c === 'c' ? 'tʃ' : 'dʒ', g); i = k + (muteI(k + 1) ? 1 : 0); }
        else { push('kk', c === 'c' ? 'k' : 'g', g); i = k + (a === 'h' ? 1 : 0); }
        continue;
      }
      if (this.simple[c]) { push(this.simple[c], c === 'z' ? 'ts' : c, g); i = k; }
    }
    return out;
  }

  ipa(s) {
    const M = { 'tʃ': 'ʧ', 'dʒ': 'ʤ', ts: 'ʦ', g: 'ɡ', kk: 'kː', y: 'i', x: 'ks', q: 'k' };
    return s.split(/([\s,.;:!?…-]+)/).map(t => {
      if (!t || /^[\s,.;:!?…-]+$/.test(t)) return t.replace(/-/g, ' ');
      const w = this.word(t);
      return w.map(({ p, d, v, s: st }) => (st ? 'ˈ' : '') + (M[p] ?? p) + (d > 1.5 * (this.visemeDurations[v] || 1) && !st && p !== 'kk' ? 'ː' : '')).join('');
    }).join('');
  }

}
export { Italian }
