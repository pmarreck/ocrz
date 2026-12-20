// @big_o {"function":"package.escape","id":"readme_escape","n":"text code units","work":"code units inspected by replaceAll","model":"O(n)"}
export function escape(text) {
  return text.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;')
}

// @big_o {"function":"package.render","id":"readme_render","n":"template and expanded bytes","work":"template scans and output bytes","model":"O(n)"}
export function render(template, fields) {
  return template.replace(/@@([A-Z_]+)@@/g, (_, key) => {
    if (!Object.hasOwn(fields, key)) throw Error('Missing page field ' + key)
    return fields[key]
  })
}
