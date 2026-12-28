"""python3 -I prep/xlsx_rows.py <file.xlsx> [sheet number]   Prints the sheets of an xlsx, and one sheet as tab-separated rows.
Standard library only (zip + XML), so a spreadsheet from a repository is read as data without a spreadsheet package.
rows(path, sheet=0) returns a list of lists of strings ('' for empty cells); sheets(path) the sheet names."""
import sys, re, zipfile, xml.etree.ElementTree as ET
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main', 'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
def _open(path):
    z = zipfile.ZipFile(path); assert sum(i.file_size for i in z.infolist()) < 200_000_000, 'unexpectedly large spreadsheet'; return z
def sheets(path): return [s.get('name') for s in ET.fromstring(_open(path).read('xl/workbook.xml')).find('m:sheets', NS)]
def rows(path, sheet=0):
    z = _open(path); wb = ET.fromstring(z.read('xl/workbook.xml')); rel = {r.get('Id'): r.get('Target') for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
    t = rel[list(wb.find('m:sheets', NS))[sheet].get('{%s}id' % NS['r'])]; t = t.lstrip('/') if t.startswith('/') else 'xl/' + t
    ss = [''.join(x.text or '' for x in si.iter('{%s}t' % NS['m'])) for si in ET.fromstring(z.read('xl/sharedStrings.xml'))] if 'xl/sharedStrings.xml' in z.namelist() else []
    out = []
    for row in ET.fromstring(z.read(t)).iter('{%s}row' % NS['m']):
        cur = {}
        for c in row.findall('m:c', NS):
            col = 0
            for ch in re.match(r'[A-Z]+', c.get('r')).group(0): col = col * 26 + ord(ch) - 64
            v = c.find('m:v', NS); cur[col - 1] = ss[int(v.text)] if c.get('t') == 's' and v is not None else ''.join(x.text or '' for x in c.iter('{%s}t' % NS['m'])) if c.get('t') == 'inlineStr' else (v.text if v is not None else '')
        out.append([cur.get(i, '') for i in range(max(cur) + 1)] if cur else [])
    return out
if __name__ == '__main__':
    print('sheets', sheets(sys.argv[1]))
    for r in rows(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0): print('\t'.join(r))
