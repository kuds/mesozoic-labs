import React from 'react';
import Link from '@docusaurus/Link';
import Heading from '@theme/Heading';
import Layout from '@theme/Layout';
import type {ArchiveBlogPost, Props} from '@theme/BlogArchivePage';

const dateFormat = new Intl.DateTimeFormat('en', {dateStyle: 'long', timeZone: 'UTC'});

// Keep the title in the main landmark and group posts under second-level headings.
export default function BlogArchivePage({archive}: Props) {
  const years = new Map<string, ArchiveBlogPost[]>();
  for (const post of archive.blogPosts) {
    const year = post.metadata.date.slice(0, 4);
    if (!years.has(year)) years.set(year, []);
    years.get(year)!.unshift(post);
  }

  return (
    <Layout title="Blog archive" description="Browse Mesozoic Labs posts by year.">
      <main>
        <header className="hero hero--primary">
          <div className="container">
            <h1 className="hero__title">Blog archive</h1>
          </div>
        </header>
        <div className="container margin-vert--lg">
          <div className="row">
            {Array.from(years, ([year, posts]) => (
              <section className="col col--4 margin-vert--lg" key={year}>
                <Heading as="h2" id={year}>{year}</Heading>
                <ul>
                  {posts.map(({metadata: {date, permalink, title}}) => (
                    <li key={permalink}>
                      <time dateTime={date}>{dateFormat.format(new Date(date))}</time>{' '}
                      <Link to={permalink}>{title}</Link>
                    </li>
                  ))}
                </ul>
              </section>
            ))}
          </div>
        </div>
      </main>
    </Layout>
  );
}
